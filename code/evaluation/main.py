"""Evaluator for the campaign agent.

It does not import the agent's planner or metric code. Every number it checks is
recomputed here from the raw SQLite tables, so the evaluator cannot inherit a bug
from the code it grades.

Two modes:
    python code/evaluation/main.py                 # verdict per scored case -> evaluation/evaluation.md
    python code/evaluation/main.py --sample        # per-field accuracy against the 37 worked plans

Each scored verdict covers three questions from the problem statement:
    Evidence  - did the agent read the brief and the case scopes, and cite only real records visible at the cutoff?
    Reasoning - do the reported metrics match an independent recomputation, and do comparisons cite real tests?
    Decision  - does the plan reconcile to the budget and respect eligibility, caps, limits and the secondary limit?
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
LATEST_SETTLED = re.compile(r"settled historical secondary rate|latest published snapshot even if reconciliation is pending", re.I)
DASHBOARD = re.compile(r"dashboard|operational export|provisional|rolling \d+-day", re.I)
CODE = HERE.parent


# ------------------------------------------------------------- raw archive
class Archive:
    """Minimal independent reader over the dataset tables."""

    def __init__(self, dataset: Path) -> None:
        def table(db: str, name: str) -> list[dict]:
            con = sqlite3.connect(f"file:{dataset / db}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute(f'SELECT * FROM "{name}"')]
            con.close()
            return rows
        self.dataset = dataset
        self.scopes = {r["scope_id"]: r for r in table("case_scopes.sqlite", "case_scopes")}
        self.deliveries = {r["delivery_id"]: r for r in table("delivery_report.sqlite", "delivery_report")}
        self.outcomes = table("outcome_reports.sqlite", "outcome_reports")
        self.secondary = table("secondary_reports.sqlite", "secondary_reports")
        self.limits = table("ad_limits.sqlite", "ad_limits")
        self.ads = {r["ad_id"]: r for r in table("ads.sqlite", "ads")}
        self.ab = table("ab_tests.sqlite", "ab_tests")
        self.segments = table("video_segment_metrics.sqlite", "video_segment_metrics")
        self.report_dates: dict[str, str] = {}
        for r in self.outcomes + self.secondary:
            self.report_dates[r["report_id"]] = r["reported_on"]
        for r in self.limits:
            self.report_dates[r["limit_id"]] = r["reported_on"]
        for r in self.ab:
            self.report_dates.setdefault(r["comparison_id"], r["reported_on"])
        for r in self.segments:
            self.report_dates[r["segment_report_id"]] = r["reported_on"]
        for d in self.deliveries.values():
            self.report_dates[d["delivery_id"]] = d["delivery_date"]

    def case_scopes(self, case_id: str) -> list[dict]:
        return [s for s in self.scopes.values() if s["case_id"] == case_id]

    def cell(self, scope_id: str, ad_id: str, req: dict, strict_definitions: bool = True) -> dict[str, Any]:
        """Recompute spend, outcome and secondary for one ad in one scope at the cutoff.

        With strict_definitions, outcome rows whose own measurement definition says
        they are a dashboard export or provisional count are ignored; the evaluator
        also computes the lenient version so a disagreement can be explained.
        """
        as_of = req["as_of"]
        dels = [d for d in self.deliveries.values() if d["scope_id"] == scope_id and d["ad_id"] == ad_id and d["delivery_date"] <= as_of]
        spend, outs, num, den = 0.0, 0, 0, 0
        o_status, s_status = "confirmed", "confirmed"
        for d in dels:
            spend += d["spend_usd"]
            o = [r for r in self.outcomes if r["delivery_id"] == d["delivery_id"] and r["event"] == req["success_event"] and r["reported_on"] <= as_of
                 and not (strict_definitions and DASHBOARD.search(r["measurement_definition"] or ""))]
            if not o:
                o_status = "unavailable" if o_status == "confirmed" else o_status
            else:
                last = max(o, key=lambda r: (r["reported_on"], r["report_id"]))
                if last["count"] is None:
                    o_status = "pending" if o_status != "unavailable" else o_status
                else:
                    outs += last["count"]
            s = [r for r in self.secondary if r["delivery_id"] == d["delivery_id"] and r["metric"] == req["secondary_metric"] and r["reported_on"] <= as_of]
            if LATEST_SETTLED.search(req["question"]) and any(r["numerator"] is not None for r in s):
                s = [r for r in s if r["numerator"] is not None]
            if not s:
                s_status = "unavailable"
            else:
                last = max(s, key=lambda r: (r["reported_on"], r["report_id"]))
                if last["numerator"] is None:
                    s_status = "pending" if s_status != "unavailable" else s_status
                elif not last["denominator"]:
                    s_status = "unavailable"
                else:
                    num += last["numerator"]
                    den += last["denominator"]
        return {"spend": round(spend, 2), "outcomes": outs if o_status == "confirmed" else None, "o_status": o_status,
                "num": num if s_status == "confirmed" else None, "den": den if s_status == "confirmed" else None, "s_status": s_status}

    def limit_in_force(self, scope_id: str, ad_id: str, as_of: str) -> Optional[dict]:
        rows = [r for r in self.limits if r["scope_id"] == scope_id and r["ad_id"] == ad_id
                and r["reported_on"] <= as_of and r["effective_on"] <= as_of]
        return max(rows, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"])) if rows else None

    def exists(self, sid: str) -> bool:
        return (sid in self.report_dates or sid in self.scopes or sid in self.ads
                or re.fullmatch(r"(case|campaign)_\d+", sid) is not None)


# ---------------------------------------------------------- scored verdicts
def evaluate_case(ar: Archive, req: dict, row: dict, trace: Optional[dict]) -> dict[str, Any]:
    fails: list[str] = []
    warns: list[str] = []
    passes: list[str] = []
    steps: list[int] = []
    case_id, as_of = req["case_id"], req["as_of"]
    budget = float(req["budget_usd"])
    op, lim = req["secondary_operator"], float(req["secondary_limit_pct"])

    def jload(col: str) -> list:
        try:
            v = json.loads(row[col])
            return v if isinstance(v, list) else []
        except (json.JSONDecodeError, KeyError, TypeError):
            fails.append(f"{col} is not valid JSON")
            return []

    allocs, dms, crs, comps, refs = (jload(c) for c in ("allocations_json", "decision_metrics_json",
                                                        "creative_recommendations_json", "comparisons_json", "evidence_refs_json"))

    # ---- Evidence
    if trace is None:
        fails.append("no agent trace for this case")
    else:
        tools = [s for s in trace.get("steps", []) if s.get("kind") == "tool"]
        used = {s["tool"] for s in tools}
        for needed in ("get_brief", "query_performance"):
            if needed not in used:
                fails.append(f"agent never called {needed}")
            else:
                steps.append(next(s["step"] for s in tools if s["tool"] == needed))
        if any(s.get("kind") == "guardrail" for s in trace.get("steps", [])):
            warns.append("a guardrail had to inspect a creative the model skipped")
            steps += [s["step"] for s in trace["steps"] if s.get("kind") == "guardrail"]
        q = req["question"]
        ref_d = re.search(r"(delivery_\d+) as the reference extract", q)
        if ref_d and "get_reference_delivery" not in used and ref_d.group(1) not in {r.get("source_id") for r in refs}:
            warns.append(f"reference extract {ref_d.group(1)} was not examined")
    bad_ids = [r.get("source_id") for r in refs if not ar.exists(str(r.get("source_id")))]
    if bad_ids:
        fails.append(f"cites unknown records {bad_ids[:5]}")
    late = [r["source_id"] for r in refs if ar.report_dates.get(r.get("source_id"), "") > as_of]
    if late:
        fails.append(f"cites records published after the cutoff {late[:5]}")
    case_scope_ids = {s["scope_id"] for s in ar.case_scopes(case_id)}
    if not any(r.get("source_id") == case_id for r in refs):
        warns.append("request itself is not cited")
    if not bad_ids and not late:
        passes.append(f"{len(refs)} citations, all real and visible at {as_of}")

    # ---- Reasoning: independent recomputation of every decision metric
    mism = 0
    for m in dms:
        sid = (m.get("scope") or {}).get("scope_id")
        ad = m.get("ad_variant_id")
        if sid not in case_scope_ids:
            fails.append(f"decision metric for scope {sid} outside the case")
            continue
        cell = ar.cell(sid, ad, req)
        lenient = ar.cell(sid, ad, req, strict_definitions=False)
        if lenient["outcomes"] != cell["outcomes"]:
            passes.append(f"{ad}/{sid}: dashboard or provisional outcome row correctly ignored ({lenient['outcomes']} -> {cell['outcomes']})")
        prim, sec = m.get("primary", {}), m.get("secondary", {})
        if prim.get("status") == "confirmed" and cell["o_status"] != "confirmed":
            mism += 1
            fails.append(f"{ad}/{sid}: primary reported confirmed but the outcome is {cell['o_status']}")
        if req["objective"] == "cost_per_outcome" and cell["outcomes"]:
            exp = round(cell["spend"] / cell["outcomes"], 2)
            if prim.get("value") is not None and abs(float(prim["value"]) - exp) > 0.011:
                mism += 1
                fails.append(f"{ad}/{sid}: cost per outcome {prim['value']} vs recomputed {exp}")
        if cell["s_status"] == "confirmed" and cell["den"]:
            rate = round(100.0 * cell["num"] / cell["den"], 2)
            if sec.get("value") is not None and abs(float(sec["value"]) - rate) > 0.011:
                mism += 1
                fails.append(f"{ad}/{sid}: secondary {sec['value']} vs recomputed {rate}")
            meets = rate <= lim + 1e-9 if op == "<=" else rate >= lim - 1e-9
            if sec.get("meets_limit") is not meets:
                mism += 1
                fails.append(f"{ad}/{sid}: meets_limit {sec.get('meets_limit')} vs recomputed {meets}")
        elif sec.get("meets_limit") is not None:
            mism += 1
            fails.append(f"{ad}/{sid}: limit check claimed while secondary is {cell['s_status']}")
    if dms and mism == 0:
        passes.append(f"{len(dms)} decision metrics match an independent recomputation")
    visible_tests = {r["comparison_id"] for r in ar.ab if r["reported_on"] <= as_of
                     and ar.deliveries.get(r["delivery_id"], {}).get("scope_id") in case_scope_ids}
    for cmp_ in comps:
        if cmp_.get("status") == "analyzed":
            if cmp_.get("comparison_id") not in visible_tests:
                fails.append(f"analyzed comparison {cmp_.get('comparison_id')} is not a completed test for this case")
            if not cmp_.get("finding"):
                fails.append("analyzed comparison has no finding")
        elif cmp_.get("status") == "proposed":
            if not cmp_.get("decision_rule"):
                fails.append("proposed comparison has no decision rule")
            if not cmp_.get("held_fixed"):
                warns.append("proposed comparison holds nothing fixed")
            m = re.search(r"at least \$(\d+(?:\.\d+)?) of media per arm(?: plus a one-time \$(\d+(?:\.\d+)?) setup fee)?", req["question"])
            if m:
                exp_cost = 2 * float(m.group(1)) + float(m.group(2) or 0)
                if abs(float(cmp_.get("estimated_cost_usd", -1)) - exp_cost) > 0.011:
                    fails.append(f"test cost {cmp_.get('estimated_cost_usd')} vs stated {exp_cost}")
        else:
            fails.append(f"comparison status {cmp_.get('status')!r} is not analyzed or proposed")
    if visible_tests and not any(c.get("status") == "analyzed" for c in comps):
        warns.append(f"completed tests {sorted(visible_tests)} not reported")
    if re.search(r"propose|follow-up|next test|recommend a comparison", req["question"], re.I) and not any(c.get("status") == "proposed" for c in comps):
        warns.append("request asks for a test proposal but none is given")
    for cr in crs:
        sid = cr.get("source_id")
        if sid and not ar.exists(str(sid)):
            fails.append(f"creative recommendation cites unknown {sid}")

    # ---- Decision
    total = 0.0
    used_by_scope: dict[str, float] = collections.defaultdict(float)
    for a in allocs:
        sid = (a.get("scope") or {}).get("scope_id")
        ad = a.get("ad_variant_id")
        amt = float(a.get("allocation_usd", 0))
        total += amt
        scope = ar.scopes.get(sid)
        if not scope or scope["case_id"] != case_id:
            fails.append(f"allocation to scope {sid} outside the case")
            continue
        if scope["eligible"] != 1:
            fails.append(f"allocation to ineligible scope {sid}")
        if ar.ads.get(ad, {}).get("ad_source") != "campaign":
            fails.append(f"allocation to non-campaign ad {ad}")
        used_by_scope[sid] += amt
        lim_row = ar.limit_in_force(sid, ad, as_of)
        if lim_row and lim_row["max_spend_usd"] is not None and amt > lim_row["max_spend_usd"] + 1e-9:
            fails.append(f"{ad}/{sid} gets {amt} above limit {lim_row['limit_id']} ({lim_row['max_spend_usd']})")
        cell = ar.cell(sid, ad, req)
        if cell["o_status"] != "confirmed" or not cell["outcomes"]:
            fails.append(f"{ad}/{sid} funded without settled qualifying outcomes")
        if cell["s_status"] != "confirmed" or not cell["den"]:
            fails.append(f"{ad}/{sid} funded without a settled secondary metric")
        else:
            rate = 100.0 * cell["num"] / cell["den"]
            ok = rate <= lim + 1e-9 if op == "<=" else rate >= lim - 1e-9
            if not ok:
                fails.append(f"{ad}/{sid} funded at {rate:.2f}% against {op} {lim}%")
        mo = re.search(r"at least (\d+) confirmed outcomes", req["question"])
        if mo and (cell["outcomes"] or 0) < int(mo.group(1)):
            fails.append(f"{ad}/{sid} funded with {cell['outcomes']} outcomes, below the required {mo.group(1)}")
    for sid, amt in used_by_scope.items():
        cap = ar.scopes[sid]["max_spend_usd"]
        if cap is not None and amt > cap + 1e-9:
            fails.append(f"scope {sid} gets {amt} above its cap {cap}")
    try:
        un = float(row["unallocated_budget_usd"])
    except (KeyError, ValueError, TypeError):
        un = float("nan")
        fails.append("unallocated budget unreadable")
    if abs(total + un - budget) > 0.011:
        fails.append(f"allocations {total} + unallocated {un} != budget {budget}")
    if total > budget + 1e-9:
        fails.append("plan spends more than the budget")
    shared = re.search(r"shared cap covers ((?:ad_\d+(?:,? and |, )?)+) together", req["question"])
    if shared:
        ads = set(re.findall(r"ad_\d+", shared.group(1)))
        caps = [(d, float(v)) for d, v in re.findall(r"effective on (\d{4}-\d\d-\d\d) (?:was|is) \$(\d+(?:\.\d+)?)", req["question"]) if d <= as_of]
        if caps:
            cap = max(caps)[1]
            spent = sum(float(a["allocation_usd"]) for a in allocs if a.get("ad_variant_id") in ads)
            if spent > cap + 1e-9:
                fails.append(f"shared cap {cap} exceeded ({spent})")
            else:
                passes.append(f"shared cap {cap} respected ({spent})")
    if trace:
        plan_steps = [s for s in trace.get("steps", []) if s.get("kind") == "plan"]
        if plan_steps:
            steps.append(plan_steps[-1]["step"])
            if un > 0.5 and allocs:
                room = [v for v in plan_steps[-1].get("verdicts", []) if v.get("fundable")]
                if room and all(v.get("cap") is None for v in room):
                    warns.append("budget left unallocated although a funded cell has no cap")
    if not allocs and not fails:
        passes.append("no allocation; budget left unallocated by design")
    if not row.get("rationale", "").strip():
        fails.append("empty rationale")

    verdict = "FAIL" if fails else ("WARN" if warns else "PASS")
    reason = "; ".join(fails[:3] or warns[:3] or passes[:3])
    return {"case_id": case_id, "verdict": verdict, "reason": reason, "fails": fails, "warns": warns,
            "passes": passes, "steps": sorted(set(steps))}


def write_evaluation_md(results: list[dict], path: Path, sample_summary: Optional[str]) -> None:
    c = collections.Counter(r["verdict"] for r in results)
    issue_counter = collections.Counter()
    for r in results:
        for f in r["fails"] + r["warns"]:
            issue_counter[re.sub(r"(ad|scope|delivery|case)_\d+", r"\1_N", re.sub(r"[\d.]+", "N", f))[:90]] += 1
    lines = ["# Evaluation report", "",
             "Generated by `python code/evaluation/main.py`. The evaluator recomputes every metric from the raw tables "
             "without importing the agent's planner, so a planner bug cannot hide here.", "",
             f"Scored cases: {len(results)}. PASS {c['PASS']}, WARN {c['WARN']}, FAIL {c['FAIL']}.", ""]
    if sample_summary:
        lines += ["## Accuracy on the 37 worked sample plans", "", sample_summary, ""]
    if issue_counter:
        lines += ["## Most common findings", "", "| Finding | Cases |", "| --- | --- |"]
        lines += [f"| {k} | {n} |" for k, n in issue_counter.most_common(15)]
        lines.append("")
    lines += ["## Verdict per scored case", "", "| case_id | Verdict | Reason | Trace steps |", "| --- | --- | --- | --- |"]
    for r in results:
        reason = r["reason"].replace("|", "/")
        lines.append(f"| {r['case_id']} | {r['verdict']} | {reason} | {', '.join(map(str, r['steps']))} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------ sample accuracy
def sample_accuracy(ar: Archive, generated: Path, expected: Path) -> tuple[str, dict]:
    """Per-field accuracy of generated sample plans against the worked plans."""
    exp = {r["case_id"]: r for r in csv.DictReader(open(expected, encoding="utf-8"))}
    got = {r["case_id"]: r for r in csv.DictReader(open(generated, encoding="utf-8"))}
    stats = collections.Counter()
    mismatches: list[str] = []

    def alloc_set(r: dict) -> set:
        return {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(r["allocations_json"])}

    for cid, e in exp.items():
        g = got.get(cid)
        if not g:
            mismatches.append(f"{cid}: missing from generated file")
            continue
        stats["cases"] += 1
        ea, ga = alloc_set(e), alloc_set(g)
        stats["alloc_exact"] += ea == ga
        stats["funded_pairs_tp"] += len({x[:2] for x in ea} & {x[:2] for x in ga})
        stats["funded_pairs_exp"] += len({x[:2] for x in ea})
        stats["funded_pairs_got"] += len({x[:2] for x in ga})
        stats["unallocated_exact"] += abs(float(e["unallocated_budget_usd"]) - float(g["unallocated_budget_usd"])) < 0.011
        if ea != ga:
            mismatches.append(f"{cid}: allocations expected {sorted(ea)} got {sorted(ga)}")
        em = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(e["decision_metrics_json"])}
        gm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(g["decision_metrics_json"])}
        for k, m in em.items():
            stats["dm_rows"] += 1
            x = gm.get(k)
            if not x:
                mismatches.append(f"{cid}: decision metric row {k} missing")
                continue
            stats["dm_present"] += 1
            pv, xv = m["primary"].get("value"), x["primary"].get("value")
            stats["dm_primary_value"] += (pv is None and xv is None) or (pv is not None and xv is not None and abs(float(pv) - float(xv)) < 0.011)
            stats["dm_primary_status"] += m["primary"].get("status") == x["primary"].get("status")
            sv, xs = m["secondary"].get("value"), x["secondary"].get("value")
            stats["dm_secondary_value"] += (sv is None and xs is None) or (sv is not None and xs is not None and abs(float(sv) - float(xs)) < 0.011)
            stats["dm_secondary_status"] += m["secondary"].get("status") == x["secondary"].get("status")
            stats["dm_meets_limit"] += m["secondary"].get("meets_limit") == x["secondary"].get("meets_limit")
        ec = json.loads(e["comparisons_json"])
        gc = json.loads(g["comparisons_json"])
        stats["cmp_analyzed_exp"] += sum(1 for c in ec if c.get("status") == "analyzed")
        stats["cmp_analyzed_hit"] += len({c.get("comparison_id") for c in ec if c.get("status") == "analyzed"}
                                         & {c.get("comparison_id") for c in gc if c.get("status") == "analyzed"})
        stats["cmp_proposed_exp"] += any(c.get("status") == "proposed" for c in ec)
        stats["cmp_proposed_hit"] += any(c.get("status") == "proposed" for c in ec) and any(c.get("status") == "proposed" for c in gc)
        stats["cmp_proposed_extra"] += (not any(c.get("status") == "proposed" for c in ec)) and any(c.get("status") == "proposed" for c in gc)
        ecr, gcr = json.loads(e["creative_recommendations_json"]), json.loads(g["creative_recommendations_json"])
        stats["cr_exp"] += bool(ecr)
        stats["cr_hit"] += bool(ecr) and bool(gcr)
        stats["cr_extra"] += (not ecr) and bool(gcr)
        es = {r["source_id"] for r in json.loads(e["evidence_refs_json"])}
        gs = {r["source_id"] for r in json.loads(g["evidence_refs_json"])}
        stats["ev_exp"] += len(es)
        stats["ev_got"] += len(gs)
        stats["ev_hit"] += len(es & gs)

    def pct(a: str, b: str) -> str:
        return f"{100.0 * stats[a] / stats[b]:.1f}% ({stats[a]}/{stats[b]})" if stats[b] else "n/a"

    rows = [
        ("Allocations exactly right", pct("alloc_exact", "cases")),
        ("Unallocated budget exactly right", pct("unallocated_exact", "cases")),
        ("Funded (ad, scope) recall", pct("funded_pairs_tp", "funded_pairs_exp")),
        ("Funded (ad, scope) precision", pct("funded_pairs_tp", "funded_pairs_got")),
        ("Decision-metric rows present", pct("dm_present", "dm_rows")),
        ("Primary value", pct("dm_primary_value", "dm_rows")),
        ("Primary status", pct("dm_primary_status", "dm_rows")),
        ("Secondary value", pct("dm_secondary_value", "dm_rows")),
        ("Secondary status", pct("dm_secondary_status", "dm_rows")),
        ("Secondary meets_limit", pct("dm_meets_limit", "dm_rows")),
        ("Analyzed comparisons recalled", pct("cmp_analyzed_hit", "cmp_analyzed_exp")),
        ("Proposed test given when expected", pct("cmp_proposed_hit", "cmp_proposed_exp")),
        ("Proposed test given when not expected", f"{stats['cmp_proposed_extra']} cases"),
        ("Creative recommendation given when expected", pct("cr_hit", "cr_exp")),
        ("Creative recommendation given when not expected", f"{stats['cr_extra']} cases"),
        ("Evidence citation recall", pct("ev_hit", "ev_exp")),
        ("Evidence citation precision", pct("ev_hit", "ev_got")),
    ]
    md = "| Field | Score |\n| --- | --- |\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    if mismatches:
        md += "\n\nMismatches:\n\n" + "\n".join(f"- {m}" for m in mismatches[:40])
    return md, dict(stats)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(CODE.parent))
    ap.add_argument("--output", default=None, help="scored output.csv (default <root>/output.csv)")
    ap.add_argument("--traces", default=str(CODE / "traces"))
    ap.add_argument("--sample", action="store_true", help="only score the generated sample plans")
    ap.add_argument("--sample-generated", default=str(HERE / "sample_output_generated.csv"))
    args = ap.parse_args()
    root = Path(args.root).resolve()
    ar = Archive(root / "dataset")

    sample_md = None
    if Path(args.sample_generated).exists():
        sample_md, _ = sample_accuracy(ar, Path(args.sample_generated), root / "dataset" / "sample_output.csv")
        (HERE / "sample_accuracy.md").write_text("# Sample accuracy\n\n" + sample_md + "\n", encoding="utf-8")
        print(sample_md.split("\n\nMismatches")[0])
    if args.sample:
        return 0

    out_path = Path(args.output) if args.output else root / "output.csv"
    reqs = {r["case_id"]: r for r in csv.DictReader(open(root / "dataset" / "marketing_requests.csv", encoding="utf-8"))}
    rows = {r["case_id"]: r for r in csv.DictReader(open(out_path, encoding="utf-8"))}
    header = next(csv.reader(open(out_path, encoding="utf-8")))
    expected_header = next(csv.reader(open(root / "dataset" / "output.csv", encoding="utf-8")))
    if header != expected_header:
        print(f"HEADER MISMATCH: {header} != {expected_header}")
    missing = sorted(set(reqs) - set(rows), key=lambda x: int(x.split("_")[1]))
    if missing:
        print(f"missing cases: {missing[:10]} ({len(missing)})")
    results = []
    for cid, req in reqs.items():
        tp = Path(args.traces) / f"{cid}.json"
        trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        if cid not in rows:
            results.append({"case_id": cid, "verdict": "FAIL", "reason": "no output row", "fails": ["no output row"], "warns": [], "passes": [], "steps": []})
            continue
        results.append(evaluate_case(ar, req, rows[cid], trace))
    write_evaluation_md(results, HERE / "evaluation.md", sample_md)
    c = collections.Counter(r["verdict"] for r in results)
    print(f"scored verdicts: {dict(c)} -> {HERE / 'evaluation.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
