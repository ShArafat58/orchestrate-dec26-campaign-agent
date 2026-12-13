"""Token usage and cost report for the run that produced output.csv."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from .llm import LLM


def write_usage_report(llm: LLM, path: Path, n_requests: int, seconds: float, input_file: str) -> None:
    u = llm.usage
    total_tokens = u.input_tokens + u.output_tokens
    cost = llm.cost()
    n = max(1, n_requests)
    lines = [
        "# Token usage and cost report",
        "",
        f"Run finished {dt.datetime.now().isoformat(timespec='seconds')} over `{input_file}` ({n_requests} requests, {seconds:.0f} s wall time).",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Endpoint chain | {'cache replay (see below)' if llm.cache_only else (llm.describe() if llm.chain else 'none (offline run)')} |",
        f"| Model calls (live) | {u.calls} |",
        f"| Calls served from disk cache | {u.cache_hits} |",
        f"| Calls no endpoint could answer (deterministic fallback) | {u.failures} |",
        f"| Input tokens | {u.input_tokens:,} |",
        f"| Output tokens | {u.output_tokens:,} |",
        f"| Total tokens | {total_tokens:,} |",
        f"| Average tokens per request | {total_tokens / n:,.0f} |",
        f"| Estimated cost at list price (USD) | {cost:,.4f} |",
        f"| Estimated cost per request (USD) | {cost / n:,.5f} |",
        "",
        "## By model endpoint",
        "",
        "| Endpoint | Live calls | Input tokens | Output tokens | Rate-limit hits | Errors | Price in / out (USD per 1M) | Est. cost (USD) | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in llm.chain:
        pin, pout = e.prices()
        c = e.input_tokens / 1e6 * pin + e.output_tokens / 1e6 * pout
        status = ("retired: " + e.retired[:80].replace("|", "/")) if e.retired else "active"
        lines.append(f"| {e.name} | {e.calls} | {e.input_tokens:,} | {e.output_tokens:,} | {e.rate_limited} | {e.errors} | "
                     f"{pin} / {pout} | {c:,.4f} | {status} |")
    if llm.cached_tokens:
        lines += [
            "",
            "## Tokens behind answers replayed from the cache",
            "",
            "Answers produced by earlier live calls of the same run (resumed across free-tier quota windows) are replayed from `code/.cache`. "
            "The provider's own token counts were stored with each answer, so the real cost of every answer in this CSV is shown here.",
            "",
            "| Endpoint that produced the answer | Answers | Input tokens | Output tokens | Est. cost at list price (USD) |",
            "| --- | --- | --- | --- | --- |",
        ]
        tot = [0, 0, 0, 0.0]
        for name, (n_, tin, tout) in sorted(llm.cached_tokens.items()):
            prov = name.split("/", 1)[0]
            from .llm import DEFAULT_PRICES
            pin, pout = DEFAULT_PRICES.get(prov, (0.0, 0.0))
            c = tin / 1e6 * pin + tout / 1e6 * pout
            tot = [tot[0] + n_, tot[1] + tin, tot[2] + tout, tot[3] + c]
            lines.append(f"| {name} | {n_} | {tin:,} | {tout:,} | {c:,.4f} |")
        lines.append(f"| **All replayed answers** | {tot[0]} | {tot[1]:,} | {tot[2]:,} | {tot[3]:,.4f} |")
        lines.append(f"| **Per request** | {tot[0] / n:,.1f} | {tot[1] / n:,.0f} | {tot[2] / n:,.0f} | {tot[3] / n:,.5f} |")
    lines += [
        "",
        "## By purpose",
        "",
        "| Purpose | Live calls | Cache hits | Input tokens | Output tokens | Failures |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for purpose, d in sorted(u.by_purpose.items()):
        lines.append(f"| {purpose} | {d.get('calls', 0)} | {d.get('cache_hits', 0)} | {d.get('input_tokens', 0):,} | "
                     f"{d.get('output_tokens', 0):,} | {d.get('failures', 0)} |")
    lines += [
        "",
        "Notes",
        "",
        "- Token counts are the provider's own usage fields. Cache hits cost nothing and add no tokens; a fresh run with an empty `code/.cache/` reproduces the live numbers.",
        "- Calls go to the first ready endpoint in the chain; a rate-limited endpoint cools down and the call moves on, so one run can mix models. The cache records which endpoint produced each answer.",
        "- Free-tier calls cost nothing in practice; the cost column is what the same tokens would cost at list price (`<PROVIDER>_PRICE_IN` / `_OUT` override).",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
