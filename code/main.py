"""Run the campaign agent over the scored requests and write output.csv.

Usage (from the repository root):
    python code/main.py                      # full scored run -> ./output.csv
    python code/main.py --limit 5            # smoke test on the first five requests
    python code/main.py --input sample_marketing_requests.csv --output code/evaluation/sample_output_generated.csv
    python code/main.py --offline            # no model calls; deterministic fallbacks only
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from agent.agent import run_case  # noqa: E402
from agent.data import DataStore, Paths  # noqa: E402
from agent.llm import LLM, load_dotenv  # noqa: E402
from agent.output import COLUMNS, check_row  # noqa: E402
from agent.usage import write_usage_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(HERE.parent), help="repository root that holds dataset/")
    ap.add_argument("--input", default="marketing_requests.csv", help="request file inside dataset/")
    ap.add_argument("--output", default=None, help="CSV path (default: <root>/output.csv)")
    ap.add_argument("--traces", default=str(HERE / "traces"), help="directory for per-case agent traces")
    ap.add_argument("--cases", default="", help="comma-separated case IDs to run")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--offline", action="store_true", help="skip all model calls")
    ap.add_argument("--cache-only", action="store_true",
                    help="replay answers already in code/.cache; any call not cached uses the deterministic fallback at once")
    ap.add_argument("--no-usage-report", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    load_dotenv(root / ".env")
    load_dotenv(HERE / ".env")
    store = DataStore(Paths(root))
    llm = LLM(HERE / ".cache" / "llm", offline=args.offline or args.cache_only)
    llm.cache_only = args.cache_only
    requests = store.load_requests(args.input)
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit:
        requests = requests[: args.limit]
    out_path = Path(args.output) if args.output else root / "output.csv"
    trace_dir = Path(args.traces)
    trace_dir.mkdir(parents=True, exist_ok=True)

    mode = ("cache replay of earlier model answers" if args.cache_only
            else llm.describe() if llm.available else "offline (deterministic fallbacks)")
    print(f"Running {len(requests)} requests with {mode}", flush=True)
    if llm.available and not args.cache_only:
        for name, ok, note in llm.ping_all():
            print(f"  {'OK  ' if ok else 'DROP'} {name}: {note[:200]}", flush=True)
        if not llm.available:
            print("No model endpoint answered. Fix code/.env and retry, or run with --offline.")
            return 2
    t0 = time.time()
    rows: dict[str, dict] = {}
    failures: list[str] = []

    def work(req):
        return req, run_case(store, req, llm)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(work, r) for r in requests]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                req, (row, trace) = fut.result()
            except Exception as e:  # keep the run going; report loudly at the end
                failures.append(repr(e))
                print(f"  case failed: {e!r}", flush=True)
                continue
            problems = check_row(row, req)
            trace["contract_check"] = problems
            if problems:
                failures.append(f"{req['case_id']}: {problems}")
            rows[req["case_id"]] = row
            (trace_dir / f"{req['case_id']}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            if i % 25 == 0 or i == len(requests):
                print(f"  {i}/{len(requests)} done ({time.time() - t0:.0f}s)", flush=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in requests:
            if r["case_id"] in rows:
                w.writerow(rows[r["case_id"]])
    print(f"Wrote {len(rows)} rows to {out_path}")

    if not args.no_usage_report:
        write_usage_report(llm, HERE / "evaluation" / "usage_report.md", n_requests=len(requests), seconds=time.time() - t0,
                           input_file=args.input)
    if llm.usage.failures:
        print(f"\n*** {llm.usage.failures} model calls could not be answered; those rows used deterministic fallbacks. ***")
        print("*** Rerun the same command later (for example after a daily quota resets): answered calls replay from")
        print("*** code/.cache at no cost and only the missing ones are sent again. ***")
        for e in llm.chain:
            if e.retired:
                print(f"***   {e.name}: {e.retired[:160]}")
        return 3
    if failures:
        print(f"{len(failures)} problems:")
        for f_ in failures[:20]:
            print("  ", f_)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
