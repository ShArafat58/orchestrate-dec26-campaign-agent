"""Build and validate the eight output columns for one case.

Numbers (allocations, decision metrics, citations of the records behind them)
are assembled here from the planner and the evidence, never from model text.
The model contributes the language fields: creative recommendations, comparison
findings and designs, and the rationale. Those are validated against the case's
real IDs before they are written, and replaced by a deterministic version when
validation fails.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Optional

from .constraints import Constraints
from .data import DataStore, Row
from .metrics import Cell, primary_value
from .planner import Plan, Verdict, value_for

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]

ID_PATTERN = re.compile(r"^(case|campaign|scope|delivery|ad|outcome-report|secondary-report|ad-limit|ab-test|arm|video-segment)[_-]\d+$")


def human_date(iso: Optional[str]) -> str:
    if not iso:
        return "a later date"
    d = date.fromisoformat(iso)
    return f"{d.strftime('%b')} {d.day}"


def pretty_metric(name: str) -> str:
    return name.replace("_", " ").replace("pct", "percent")


def money(x: float) -> str:
    return f"${x:,.0f}" if float(x).is_integer() else f"${x:,.2f}"


# ---------------------------------------------------------------- decision rows
def decision_metrics(req: Row, cells: list[Cell], c: Constraints, plan: Plan) -> list[dict]:
    op, limit = req["secondary_operator"], float(req["secondary_limit_pct"])
    objective = req["objective"]
    unit = "count" if objective == "max_confirmed_outcomes" else "USD"
    verdict_by = {(v.cell.scope_id, v.cell.ad_id): v for v in plan.verdicts}
    funded = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in plan.allocations}
    rows = []
    ordered = sorted((x for x in cells if x.eligible), key=lambda x: ((x.scope_id, x.ad_id) not in funded, x.scope_id, x.ad_id))
    for cell in ordered:
        val = primary_value(cell, objective, value_for(c, cell.ad_id))
        p_status = cell.outcome_status if val is not None or cell.outcome_status != "confirmed" else "unavailable"
        rate = cell.sec_rate
        row: dict[str, Any] = {
            "ad_variant_id": cell.ad_id,
            "scope": {"scope_id": cell.scope_id},
            "spend_usd": cell.spend,
            "qualifying_outcomes": cell.outcomes,
            "primary": {"name": objective, "unit": unit, "value": val, "status": p_status},
            "secondary": {"name": req["secondary_metric"], "unit": "percent",
                          "value": round(rate, 2) if rate is not None else None,
                          "status": cell.sec_status, "limit": limit, "operator": op,
                          "meets_limit": cell.meets_limit(op, limit)},
        }
        if cell.sec_status == "confirmed":
            row["secondary"]["numerator"] = cell.sec_num
            row["secondary"]["denominator"] = cell.sec_den
        v = verdict_by.get((cell.scope_id, cell.ad_id))
        if v is not None and v.projected_outcomes is not None:
            price = c.block_prices.get((cell.scope_id, cell.ad_id))
            row["forecast"] = {"status": "projected", "block_price_usd": price,
                               "projected_outcomes": v.projected_outcomes,
                               "projected_net_value_usd": v.projected_net}
        rows.append(row)
    return rows


# ------------------------------------------------------------------ citations
def evidence_refs(store: DataStore, req: Row, cells: list[Cell], c: Constraints, plan: Plan,
                  extra: list[dict], ab_results: list[dict], segment_ids: list[str]) -> list[dict]:
    refs: list[dict] = []
    seen: set[str] = set()

    def add(source_id: Optional[str], detail: str) -> None:
        if source_id and source_id not in seen and detail:
            seen.add(source_id)
            refs.append({"source_id": source_id, "detail": detail})

    obj_text = {"cost_per_outcome": "Lower cost per", "max_confirmed_outcomes": "Maximize confirmed",
                "net_value": "Maximize net contribution from"}[req["objective"]]
    add(req["case_id"], f"{obj_text} {pretty_metric(req['success_event'])}. Budget {money(float(req['budget_usd']))}, "
                        f"{pretty_metric(req['secondary_metric'])} {req['secondary_operator']} {req['secondary_limit_pct']}%, "
                        f"evidence cutoff {human_date(req['as_of'])}.")
    funded = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in plan.allocations}
    by_scope: dict[str, list[Cell]] = {}
    for cell in cells:
        by_scope.setdefault(cell.scope_id, []).append(cell)
    verdict_by = {(v.cell.scope_id, v.cell.ad_id): v for v in plan.verdicts}
    funded_cpos = [x.cpo for x in cells if (x.scope_id, x.ad_id) in funded and x.cpo is not None]
    best_funded_cpo = min(funded_cpos) if funded_cpos else None
    for sid, group in sorted(by_scope.items(), key=lambda kv: (not group_has_funded(kv[1], funded), kv[0])):
        scope = group[0].scope
        if scope.get("eligible") == 1:
            cap = scope.get("max_spend_usd")
            add(sid, f"Eligible placement in {scope.get('region')} ({scope.get('os')}, {scope.get('age_band')}). "
                     + (f"Spend cap {money(cap)}." if cap is not None else "No scope cap; ad limits apply."))
        else:
            add(sid, f"{scope.get('region')} {scope.get('device')}/{scope.get('os')} audience '{scope.get('audience')}' is not eligible for booking.")
        for cell in sorted(group, key=lambda x: ((x.scope_id, x.ad_id) not in funded, x.ad_id)):
            if not cell.eligible and (cell.scope_id, cell.ad_id) not in funded:
                # Ineligible results are cited only when they look better than what was funded,
                # because that is the comparison a reader could get wrong.
                if cell.outcome_reports and cell.cpo is not None and best_funded_cpo is not None and cell.cpo < best_funded_cpo:
                    add(cell.outcome_reports[-1], f"{scope.get('region')} result for {cell.ad_id} came from an ineligible audience "
                                                  f"({cell.outcomes} outcomes on {money(cell.spend)}); not bookable.")
                continue
            region = scope.get("region")
            if cell.outcome_status == "confirmed":
                cpo = f", {money(round(cell.spend / cell.outcomes, 2))} each" if cell.outcomes else ""
                add(cell.outcome_reports[-1] if cell.outcome_reports else None,
                    f"{region} {cell.ad_id}: {cell.outcomes} qualifying outcomes on {money(cell.spend)} spend{cpo}.")
            else:
                pend = [n for n in cell.notes]
                add(cell.outcome_reports[-1] if cell.outcome_reports else None,
                    f"{region} {cell.ad_id}: qualifying outcome is {cell.outcome_status} at the cutoff"
                    + (f" ({pend[0]})." if pend else "."))
            if cell.sec_status == "confirmed":
                add(cell.sec_reports[-1] if cell.sec_reports else None,
                    f"{pretty_metric(req['secondary_metric']).capitalize()} for {cell.ad_id} in {region} was "
                    f"{cell.sec_num} of {cell.sec_den} ({cell.sec_rate:.2f}%).")
            elif cell.sec_reports:
                add(cell.sec_reports[-1], f"{pretty_metric(req['secondary_metric']).capitalize()} for {cell.ad_id} in {region} is "
                                          f"{cell.sec_status}" + (f"; expected {human_date(cell.sec_settles_on)}." if cell.sec_settles_on else "."))
            for d in sorted(cell.deliveries, key=lambda x: x["delivery_id"]):
                add(d["delivery_id"], f"{cell.ad_id} ran in {region} on {human_date(d['delivery_date'])}. {money(d['spend_usd'])} spent, "
                                      f"{d['impressions']:,} impressions, {d['clicks']:,} clicks.")
            v = verdict_by.get((cell.scope_id, cell.ad_id))
            if v:
                for lid in v.limit_ids:
                    lim = next((r for r in store.limits if r["limit_id"] == lid), None)
                    if lim:
                        add(lid, f"{cell.ad_id} in {region}: limit in force from {human_date(lim['effective_on'])}"
                                 + (f", max {money(lim['max_spend_usd'])}" if lim["max_spend_usd"] is not None else "")
                                 + f". {lim['reason'][:160]}")
    for ab in ab_results:
        arms = ab.get("arms", [])
        desc = "; ".join(f"{a['arm_id']} {','.join(a['ads'])}: {a['outcomes']} outcomes on {money(a['spend_usd'])}"
                         + (f", secondary {a['sec_num']}/{a['sec_den']}" if a.get("secondary_rate_pct") is not None else "")
                         for a in arms)
        add(ab["comparison_id"], f"Completed comparison read at cutoff. {desc}.")
    for sid in segment_ids:
        seg = next((s for s in store.segments if s["segment_report_id"] == sid), None)
        if seg:
            add(sid, f"{seg['delivery_id']} {fmt(seg['segment_start_ms'])}–{fmt(seg['segment_end_ms'])}: "
                     f"{seg['playbacks_at_start']} playbacks at start, {seg['cta_clicks']} CTA clicks.")
    if c.reference_delivery:
        d = store.delivery_by_id.get(c.reference_delivery)
        if d:
            scope = store.scope_by_id.get(d["scope_id"], {})
            src = store.ads.get(d["ad_id"], {}).get("ad_source")
            add(c.reference_delivery, f"Reference extract: {src} ad {d['ad_id']} in {scope.get('region')}, "
                                      f"{'eligible' if scope.get('eligible') == 1 else 'not an eligible client scope'}; "
                                      f"spend {money(d['spend_usd'])} on {human_date(d['delivery_date'])}.")
    for e in extra:
        sid = str(e.get("source_id", ""))
        if valid_source(store, req, sid):
            add(sid, str(e.get("detail", ""))[:300])
    return refs


def group_has_funded(group: list[Cell], funded: set) -> bool:
    return any((c.scope_id, c.ad_id) in funded for c in group)


def fmt(ms: int) -> str:
    s = ms / 1000.0
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


def valid_source(store: DataStore, req: Row, sid: str) -> bool:
    """A citation must name a real record or the request itself."""
    if not ID_PATTERN.match(sid):
        return False
    if sid == req["case_id"] or sid == req["campaign_id"]:
        return True
    if sid.startswith("scope_"):
        return sid in store.scope_by_id
    if sid.startswith("delivery_"):
        return sid in store.delivery_by_id
    if sid.startswith("ad_"):
        return sid in store.ads
    if sid.startswith("outcome-report_"):
        return any(r["report_id"] == sid for r in store.outcomes)
    if sid.startswith("secondary-report_"):
        return any(r["report_id"] == sid for r in store.secondary)
    if sid.startswith("ad-limit_"):
        return any(r["limit_id"] == sid for r in store.limits)
    if sid.startswith("ab-test_"):
        return sid in store.ab_by_comparison
    if sid.startswith("video-segment_"):
        return any(r["segment_report_id"] == sid for r in store.segments)
    return False


# ------------------------------------------------------------- validation
def validate_creatives(items: Any, case_ads: set[str]) -> list[dict]:
    """Keep well-formed creative recommendations that name this case's ads (or a new idea)."""
    out = []
    if not isinstance(items, list):
        return out
    for it in items[:4]:
        if not isinstance(it, dict):
            continue
        ad = it.get("ad_variant_id")
        if ad is not None and ad not in case_ads:
            continue
        element, change = it.get("element"), it.get("proposed_change")
        if not isinstance(element, str) or not isinstance(change, str) or not element.strip() or not change.strip():
            continue
        row = {"ad_variant_id": ad, "element": element.strip()[:120], "proposed_change": change.strip()[:400]}
        for k in ("reference", "reason", "source_id"):
            if isinstance(it.get(k), str) and it[k].strip():
                row[k] = it[k].strip()[:300]
        out.append(row)
    return out


def validate_comparisons(items: Any, analyzed_ids: set[str], arm_ids: dict[str, list[str]]) -> list[dict]:
    """Enforce the comparison schema: lists of strings, real IDs for analyzed tests, null for proposals."""
    out = []
    if not isinstance(items, list):
        return out
    for it in items[:3]:
        if not isinstance(it, dict):
            continue
        status = it.get("status")
        arms, varied, fixed = it.get("arms"), it.get("varied"), it.get("held_fixed")
        if not all(isinstance(x, list) and x and all(isinstance(s, str) for s in x) for x in (arms, varied, fixed)):
            continue
        row: dict[str, Any] = {"status": status, "arms": arms[:4], "varied": varied[:4], "held_fixed": fixed[:10]}
        if status == "analyzed":
            cid = it.get("comparison_id")
            if cid not in analyzed_ids:
                continue
            row["comparison_id"] = cid
            row["arms"] = [a for a in arms if a in arm_ids.get(cid, [])] or arm_ids.get(cid, [])
            if not isinstance(it.get("finding"), str):
                continue
            row["finding"] = it["finding"][:700]
        elif status == "proposed":
            row["comparison_id"] = None
            if not isinstance(it.get("decision_rule"), str):
                continue
            row["decision_rule"] = it["decision_rule"][:500]
        else:
            continue
        for k in ("estimated_cost_usd", "available_for_test_usd"):
            if isinstance(it.get(k), (int, float)):
                row[k] = it[k]
        for k in ("fits_budget", "fits_deadline"):
            if isinstance(it.get(k), bool):
                row[k] = it[k]
        for k in ("sample_size_per_arm", "result_date", "start_date"):
            if isinstance(it.get(k), (int, str)):
                row[k] = it[k]
        out.append(row)
    return out


def compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def check_row(row: dict[str, Any], req: Row) -> list[str]:
    """Final contract check for one output record."""
    problems = []
    for col in COLUMNS:
        if col not in row:
            problems.append(f"missing {col}")
    for col in COLUMNS:
        if col.endswith("_json"):
            try:
                v = json.loads(row[col])
                if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
                    problems.append(f"{col} is not an array of objects")
            except (json.JSONDecodeError, TypeError):
                problems.append(f"{col} is not JSON")
    try:
        allocs = json.loads(row["allocations_json"])
        total = sum(float(a["allocation_usd"]) for a in allocs)
        if abs(total + float(row["unallocated_budget_usd"]) - float(req["budget_usd"])) > 0.011:
            problems.append("allocations and unallocated do not reconcile to the budget")
        if any(float(a["allocation_usd"]) <= 0 for a in allocs):
            problems.append("non-positive allocation")
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        problems.append("allocations unreadable")
    if not str(row.get("rationale", "")).strip():
        problems.append("empty rationale")
    return problems
