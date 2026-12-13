"""Tools the campaign agent can call. Each returns compact JSON-ready data.

All tools are bound to one request and its cutoff, so a tool cannot leak a
report published after `as_of`. Every call is appended to the case trace with
its arguments and a short result summary; the evaluator replays the trace to
check what evidence the agent actually looked at.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Optional

from .constraints import Constraints
from .data import DataStore, Row
from .llm import LLM, LLMError
from .media import fmt_ms, image_frames, media_files, video_frames
from .metrics import Cell, build_cells, cell_summary, read_outcome, read_secondary
from .planner import ad_limit


@dataclass
class CaseContext:
    store: DataStore
    req: Row
    llm: LLM
    cells: list[Cell]
    constraints: Constraints
    trace: list[dict] = field(default_factory=list)
    creative_checks: dict[str, dict] = field(default_factory=dict)  # ad_id -> verdict
    viewed: set[str] = field(default_factory=set)  # source IDs the agent looked at

    @property
    def as_of(self) -> str:
        return self.req["as_of"]

    def log(self, kind: str, **data: Any) -> None:
        self.trace.append({"step": len(self.trace) + 1, "kind": kind, **data})


# ---------------------------------------------------------------------- helpers
def case_ad_ids(ctx: CaseContext) -> set[str]:
    return {c.ad_id for c in ctx.cells}


def played_window(ctx: CaseContext, delivery_id: str) -> Optional[tuple[int, int]]:
    segs = ctx.store.visible_segments(delivery_id, ctx.as_of)
    if not segs:
        return None
    return min(s["segment_start_ms"] for s in segs), max(s["segment_end_ms"] for s in segs)


def ab_tests_for_case(ctx: CaseContext) -> list[str]:
    ids: list[str] = []
    for c in ctx.cells:
        for d in c.deliveries:
            for r in ctx.store.visible_ab(d["delivery_id"], ctx.as_of):
                if r["comparison_id"] not in ids:
                    ids.append(r["comparison_id"])
    return ids


def analyze_ab(ctx: CaseContext, comparison_id: str) -> dict[str, Any]:
    """Per-arm pooled results of a completed comparison, read at the cutoff."""
    rows = [r for r in ctx.store.ab_by_comparison.get(comparison_id, []) if r["reported_on"] <= ctx.as_of]
    req = ctx.req
    arms: dict[str, dict[str, Any]] = {}
    design: dict[str, str] = {}
    for r in sorted(rows, key=lambda x: (x["arm_id"], x["delivery_id"])):
        d = ctx.store.delivery_by_id.get(r["delivery_id"])
        if not d:
            continue
        scope = ctx.store.scope_by_id.get(d["scope_id"], {})
        o = read_outcome(ctx.store, d["delivery_id"], req["success_event"], ctx.as_of)
        s = read_secondary(ctx.store, d["delivery_id"], req["secondary_metric"], ctx.as_of)
        arm = arms.setdefault(r["arm_id"], {"arm_id": r["arm_id"], "deliveries": [], "spend_usd": 0.0,
                                            "outcomes": 0, "outcome_status": "confirmed", "sec_num": 0,
                                            "sec_den": 0, "sec_status": "confirmed", "ads": [], "report_ids": []})
        arm["deliveries"].append({
            "delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "scope_id": d["scope_id"],
            "region": scope.get("region"), "audience": scope.get("audience"), "scope_eligible": scope.get("eligible"),
            "date": d["delivery_date"], "spend_usd": d["spend_usd"], "impressions": d["impressions"],
            "clicks": d["clicks"], "outcome": o.count, "outcome_status": o.status,
            "outcome_report": o.report_id, "outcome_definition": o.definition,
            "secondary": f"{s.numerator}/{s.denominator}" if s.status == "confirmed" else s.status,
            "secondary_report": s.report_id, "assignment": r["assignment_method"][:300]})
        if d["ad_id"] not in arm["ads"]:
            arm["ads"].append(d["ad_id"])
        arm["spend_usd"] = round(arm["spend_usd"] + float(d["spend_usd"]), 2)
        arm["report_ids"] += [x for x in (o.report_id, s.report_id) if x]
        if o.status == "confirmed":
            arm["outcomes"] += o.count or 0
        else:
            arm["outcome_status"] = o.status
        if s.status == "confirmed":
            arm["sec_num"] += s.numerator or 0
            arm["sec_den"] += s.denominator or 0
        else:
            arm["sec_status"] = s.status
        design.setdefault("changed_element", r["changed_element"])
        design.setdefault("held_fixed", r["held_fixed"])
        design["reported_on"] = r["reported_on"]
    op, lim = req["secondary_operator"], float(req["secondary_limit_pct"])
    for a in arms.values():
        a["cost_per_outcome"] = round(a["spend_usd"] / a["outcomes"], 2) if a["outcome_status"] == "confirmed" and a["outcomes"] else None
        if a["sec_status"] == "confirmed" and a["sec_den"]:
            rate = 100.0 * a["sec_num"] / a["sec_den"]
            a["secondary_rate_pct"] = round(rate, 2)
            a["meets_limit"] = rate <= lim + 1e-9 if op == "<=" else rate >= lim - 1e-9
        else:
            a["secondary_rate_pct"] = None
            a["meets_limit"] = None
        a["eligible_only"] = all(x["scope_eligible"] == 1 for x in a["deliveries"])
    ctx.viewed.add(comparison_id)
    return {"comparison_id": comparison_id, "design": design, "arms": list(arms.values())}


def compute_test_timing(start_date: str, needed_per_arm: int, assign_per_arm_per_day: int,
                        review_days: int, available_per_arm: Optional[int] = None,
                        review_by: Optional[str] = None) -> dict[str, Any]:
    """Result date = start + full delivery days + full review days (start is day zero)."""
    if assign_per_arm_per_day <= 0:
        return {"error": "assign_per_arm_per_day must be positive"}
    delivery_days = -(-needed_per_arm // assign_per_arm_per_day)
    start = date.fromisoformat(start_date)
    result = start + timedelta(days=delivery_days + review_days)
    out: dict[str, Any] = {"delivery_days": delivery_days, "review_days": review_days,
                           "result_date": result.isoformat()}
    if available_per_arm is not None:
        out["enough_people"] = available_per_arm >= needed_per_arm
    if review_by:
        out["fits_deadline"] = result.isoformat() <= review_by and out.get("enough_people", True)
    return out


# ------------------------------------------------------------------------ tools
def tool_get_brief(ctx: CaseContext) -> dict[str, Any]:
    text = ctx.store.brief(ctx.req["campaign_id"])
    ctx.viewed.add(ctx.req["campaign_id"])
    return {"campaign_id": ctx.req["campaign_id"], "brief": text[:3500]}


def tool_query_performance(ctx: CaseContext, scope_id: Optional[str] = None) -> dict[str, Any]:
    rows = [cell_summary(c) for c in ctx.cells if scope_id in (None, c.scope_id)]
    for r in rows:
        ctx.viewed.update(r["outcome_reports"] + r["secondary_reports"] + r["deliveries"] + [r["scope_id"]])
    return {"cells": rows}


def tool_get_limits(ctx: CaseContext, scope_id: str) -> dict[str, Any]:
    cur, fut = [], []
    for r in ctx.store.visible_limits(scope_id, ctx.as_of):
        cur.append({k: r[k] for k in ("limit_id", "ad_id", "max_spend_usd", "remaining_capacity", "effective_on", "reason")})
    for r in ctx.store.future_limits(scope_id, ctx.as_of):
        fut.append({k: r[k] for k in ("limit_id", "ad_id", "max_spend_usd", "effective_on", "reason")})
    in_force = {}
    for ad in sorted({r["ad_id"] for r in cur}):  # sorted: set order changes between processes and broke cache replay
        lim, _ = ad_limit(ctx.store, scope_id, ad, ctx.as_of)
        if lim:
            in_force[ad] = lim["limit_id"]
    ctx.viewed.update(r["limit_id"] for r in cur)
    return {"scope_id": scope_id, "in_force_by_ad": in_force, "visible_limits": cur, "not_yet_effective": fut}


def tool_get_ab_test(ctx: CaseContext, comparison_id: str) -> dict[str, Any]:
    if comparison_id not in ab_tests_for_case(ctx):
        return {"error": f"{comparison_id} is not a completed comparison visible for this case"}
    return analyze_ab(ctx, comparison_id)


def tool_get_video_segments(ctx: CaseContext, delivery_id: str) -> dict[str, Any]:
    segs = ctx.store.visible_segments(delivery_id, ctx.as_of)
    out = []
    for s in segs:
        starts = s["playbacks_at_start"]
        out.append({"segment_id": s["segment_report_id"], "window": f"{fmt_ms(s['segment_start_ms'])}–{fmt_ms(s['segment_end_ms'])}",
                    "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
                    "playbacks_at_start": starts, "playbacks_at_end": s["playbacks_at_end"],
                    "retention_pct": round(100.0 * s["playbacks_at_end"] / starts, 1) if starts else None,
                    "cta_clicks": s["cta_clicks"],
                    "cta_clicks_per_100_starts": round(100.0 * s["cta_clicks"] / starts, 2) if starts and s["cta_clicks"] is not None else None})
        ctx.viewed.add(s["segment_report_id"])
    return {"delivery_id": delivery_id, "segments": out}


def tool_get_ad(ctx: CaseContext, ad_id: str) -> dict[str, Any]:
    ad = ctx.store.ads.get(ad_id)
    if not ad:
        return {"error": f"unknown ad {ad_id}"}
    ctx.viewed.add(ad_id)
    return {"ad_id": ad_id, "brand": ad["brand"], "source": ad["ad_source"], "copy": ad["ad_copy"],
            "cta": ad["cta"], "media": [p.name for p in media_files(ctx.store.paths.dataset, ad["media_path"])]}


def tool_get_reference_delivery(ctx: CaseContext, delivery_id: str) -> dict[str, Any]:
    d = ctx.store.delivery_by_id.get(delivery_id)
    if not d or d["delivery_date"] > ctx.as_of:
        return {"error": f"{delivery_id} is not visible at the cutoff"}
    ad = ctx.store.ads.get(d["ad_id"], {})
    scope = ctx.store.scope_by_id.get(d["scope_id"], {})
    reports = [{k: r[k] for k in ("report_id", "event", "stage", "count", "reported_on", "settles_on", "measurement_definition")}
               for r in ctx.store.visible_outcomes(delivery_id, ctx.as_of)]
    secs = [{k: r[k] for k in ("report_id", "metric", "numerator", "denominator", "window_days", "reported_on")}
            for r in ctx.store.visible_secondary(delivery_id, ctx.as_of)]
    ctx.viewed.add(delivery_id)
    return {"delivery": d, "ad_source": ad.get("ad_source"), "brand": ad.get("brand"), "ad_copy": (ad.get("ad_copy") or "")[:300],
            "scope": {k: scope.get(k) for k in ("scope_id", "case_id", "region", "audience", "channel", "device", "os", "language", "eligible")},
            "client_success_event": ctx.req["success_event"], "outcome_reports": reports, "secondary_reports": secs}


def tool_get_peer_ads(ctx: CaseContext) -> dict[str, Any]:
    peers = build_cells(ctx.store, ctx.req, include_peers=True)
    out = []
    for c in peers:
        if c.ad_source == "campaign":
            continue
        ad = ctx.store.ads.get(c.ad_id, {})
        defs = []
        for d in c.deliveries:
            for r in ctx.store.visible_outcomes(d["delivery_id"], ctx.as_of):
                if r["measurement_definition"]:
                    defs.append({"report_id": r["report_id"], "event": r["event"], "count": r["count"], "definition": r["measurement_definition"]})
        out.append({"ad_id": c.ad_id, "brand": ad.get("brand"), "copy": (ad.get("ad_copy") or "")[:400], "cta": ad.get("cta"),
                    "media": ad.get("media_path"), "scope_id": c.scope_id, "deliveries": [d["delivery_id"] for d in c.deliveries],
                    "spend_usd": c.spend, "event_reports": defs})
        ctx.viewed.add(c.ad_id)
    return {"peer_ads": out}


def tool_inspect_creative(ctx: CaseContext, ad_id: str, question: str, delivery_id: Optional[str] = None) -> dict[str, Any]:
    """Look at the real image or the played video window and answer a placement question.

    The answer is cached per (ad, delivery, question) inside the case so repeated
    looks cost nothing, and the verdict is stored for the planner.
    """
    ad = ctx.store.ads.get(ad_id)
    if not ad:
        return {"error": f"unknown ad {ad_id}"}
    files = media_files(ctx.store.paths.dataset, ad["media_path"])
    window = None
    if delivery_id is None:
        for c in ctx.cells:
            if c.ad_id == ad_id and c.eligible:
                for d in c.deliveries:
                    if played_window(ctx, d["delivery_id"]):
                        delivery_id = d["delivery_id"]
                        break
    if delivery_id:
        window = played_window(ctx, delivery_id)
    frames = []
    kind = "none"
    if files and files[0].suffix.lower() == ".mp4":
        kind = "video"
        frames = video_frames(files[0], window[0] if window else None, window[1] if window else None, n=min(5, ctx.llm.max_images))
    elif files:
        kind = "image"
        frames = image_frames(files[:min(5, ctx.llm.max_images)])
    meta = {"ad_id": ad_id, "copy": ad["ad_copy"], "cta": ad["cta"], "media": [f.name for f in files], "kind": kind,
            "played_window": f"{fmt_ms(window[0])}–{fmt_ms(window[1])}" if window else None, "delivery_id": delivery_id}
    ctx.viewed.add(ad_id)
    system = ("You review ad creatives for a placement approval desk. Judge only what is visible in the frames "
              "and the copy given. Answer with one JSON object: {\"satisfies\": true|false|null, "
              "\"evidence\": \"<what you see, with the frame timestamp or image detail>\", "
              "\"timestamp\": \"mm:ss-mm:ss or null\", \"visible_elements\": [\"short phrases\"]}. Use null only "
              "when the frames cannot show the answer.")
    user = json.dumps({"question": question, "creative": meta}, ensure_ascii=False)
    try:
        if not frames:
            raise LLMError("no frames available")
        ans = ctx.llm.json_call(system, user, purpose="inspect_creative", images=frames, max_tokens=500)
        verdict = {"ad_id": ad_id, "question": question, "satisfies": ans.get("satisfies"), "evidence": str(ans.get("evidence", ""))[:400],
                   "timestamp": ans.get("timestamp"), "visible_elements": ans.get("visible_elements", [])[:8],
                   "method": "vision", "frames": len(frames), **{k: meta[k] for k in ("played_window", "delivery_id", "media")}}
    except LLMError as e:
        verdict = {"ad_id": ad_id, "question": question, "satisfies": None, "evidence": f"vision unavailable ({e}); judged from copy and file names only",
                   "method": "text_only", **{k: meta[k] for k in ("played_window", "delivery_id", "media", "copy", "cta")}}
    ctx.creative_checks[ad_id] = verdict
    return verdict


def tool_test_timing(ctx: CaseContext, start_date: str, needed_per_arm: int, assign_per_arm_per_day: int,
                     review_days: int, available_per_arm: Optional[int] = None, review_by: Optional[str] = None) -> dict[str, Any]:
    return compute_test_timing(start_date, int(needed_per_arm), int(assign_per_arm_per_day), int(review_days),
                               None if available_per_arm is None else int(available_per_arm), review_by)


TOOLS: dict[str, tuple[Callable[..., dict], str]] = {
    "get_brief": (tool_get_brief, "get_brief() -> the campaign brief (goal, audience, qualifying outcome, budget)."),
    "query_performance": (tool_query_performance, "query_performance(scope_id=None) -> pooled spend, outcomes, cost per outcome and secondary counts per ad and scope at the cutoff."),
    "get_limits": (tool_get_limits, "get_limits(scope_id) -> ad limits in force, superseded and not yet effective, with their notes."),
    "get_ab_test": (tool_get_ab_test, "get_ab_test(comparison_id) -> both arms of a completed comparison with pooled results and design text."),
    "get_video_segments": (tool_get_video_segments, "get_video_segments(delivery_id) -> playback and CTA clicks by timestamp window."),
    "get_ad": (tool_get_ad, "get_ad(ad_id) -> copy, CTA and media file names of one ad."),
    "inspect_creative": (tool_inspect_creative, "inspect_creative(ad_id, question, delivery_id=None) -> looks at the real image or the played video window and answers a yes/no placement question with visible evidence."),
    "get_reference_delivery": (tool_get_reference_delivery, "get_reference_delivery(delivery_id) -> a named delivery with its scope, source and report definitions, to judge whether it is a fair benchmark."),
    "get_peer_ads": (tool_get_peer_ads, "get_peer_ads() -> peer (competitor) ads attached to this case, with copy and measurement definitions."),
    "test_timing": (tool_test_timing, "test_timing(start_date, needed_per_arm, assign_per_arm_per_day, review_days, available_per_arm=None, review_by=None) -> result date of a proposed test (start is day zero)."),
}


def run_tool(ctx: CaseContext, name: str, args: dict[str, Any]) -> dict[str, Any]:
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        clean = {k: v for k, v in (args or {}).items() if re.fullmatch(r"[a-z_]+", str(k))}
        result = fn[0](ctx, **clean)
    except TypeError as e:
        result = {"error": f"bad arguments for {name}: {e}"}
    ctx.log("tool", tool=name, args=args, result_summary=json.dumps(result, ensure_ascii=False, default=str)[:600])
    return result
