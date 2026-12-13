"""The campaign agent: a bounded, model-driven tool loop followed by a checked plan.

Control flow for one request
1. Read the request rules exactly (constraints.extract_rules) and build an
   evidence overview at the cutoff.
2. Tool loop (at most MAX_STEPS model turns). The model chooses which tools to
   call next: inspect a creative, open an A/B test, read video segments, check a
   reference delivery or a peer ad, compute a test date. It stops by answering
   `finish` with its reading of the request's rules. The loop also stops when the
   model repeats a call it already made or the step budget runs out.
3. Guardrails: if a placement requirement exists and a fundable ad was never
   inspected, the runtime inspects it before planning. Model-read constraints are
   validated and merged with the exact pattern-read ones.
4. The deterministic planner allocates the budget.
5. The model writes the language fields from the plan and evidence; IDs and
   numbers are validated, test feasibility is recomputed in code.

Without an API key every step has a deterministic fallback so the pipeline still
produces a complete, valid row; the trace records which path ran.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from .constraints import Constraints, FixedOption, SharedCap, extract_rules, validate
from .data import DataStore, Row
from .llm import LLM, LLMError
from .media import fmt_ms, media_files
from .metrics import build_cells, cell_summary
from .output import (valid_source, compact, decision_metrics, evidence_refs, human_date, money, pretty_metric,
                     validate_comparisons, validate_creatives)
from .planner import Plan, ad_limit, plan as make_plan
from .tools import (TOOLS, CaseContext, ab_tests_for_case, analyze_ab, played_window, run_tool)

MAX_STEPS = 6
REQUIREMENT_WORDS = re.compile(r"requir|must|approv|cleared|sign(?:ed)?[ -]?off|placement note|placement review|"
                               r"slot|only (?:if|the)|go live|trafficking|handoff", re.I)

AGENT_SYSTEM = """You are a media-planning agent at a marketing agency. For one client request you gather evidence with tools, then state the request's binding rules. A separate planner does the budget arithmetic from your rules and the evidence, so focus on reading the evidence and the request correctly.

Ground rules
- Only records visible at the cutoff (as_of) count. Pending or unavailable results cannot justify spend.
- Book only eligible client scopes and campaign ads. Peer ads and ineligible audiences are context, never bookable.
- A creative claim needs the real asset. When the request or a signed limit note sets a placement or creative requirement, call inspect_creative for every candidate ad with that requirement as the question, using the delivery whose played window matters.
- Use get_ab_test for completed comparisons that bear on the question, and get_video_segments when a timestamp or opening matters.
- Use get_reference_delivery when the request names a reference extract, and get_peer_ads when it asks about a peer creative.
- Use test_timing when the request or a limit note gives test dates, roster sizes or daily assignment rates.
- Limit notes: only the note in force at the cutoff binds (the overview marks it). "Provisional", "Preliminary", "Earlier" notes are superseded; "Next", "Revised after the next check" or notes effective after the cutoff are not yet in force.
- A signed handoff that says "apply the limit to the footage that actually played" means judge the delivery's played window, not the whole master video. "Check the media as served" means judge the ad's own asset, not a preview master.
- A reference extract or peer result is a usable benchmark only when its goal, audience, outcome definition and measurement window match the client's. Say so when they do not.
- Outcome rows whose definition says dashboard, operational export or provisional are not the qualifying count.

Reply with exactly one JSON object per turn:
{"thought": "<one sentence>", "actions": [{"tool": "<name>", "args": {...}}]}   (one to three tool calls)
or, when you have what you need:
{"thought": "<one sentence>", "finish": {
  "min_outcomes": <int or null>,
  "single_block": <true if at most one indivisible block or full-budget alternative may be booked>,
  "required_creative": "<the placement/creative requirement in force, or null>",
  "allowed_ads": [<ad IDs whose real creative satisfies that requirement>] or null when there is no requirement,
  "value_per_outcome": {"ad_xx": <signed contribution per qualifying outcome before incentives>},
  "shared_caps": [{"ads": ["ad_xx", "ad_yy"], "cap_usd": <number in force at the cutoff>}],
  "exclude_scopes": [<scope IDs the request explicitly closes for this buy>],
  "fixed_options": [{"name": "<option name>", "items": [{"ad_id": "ad_xx", "scope_id": "scope_xx", "usd": <spend>}], "projected_outcomes": <n>, "projected_secondary_numerator": <n or null>, "projected_secondary_denominator": <n or null>}] or [] (only when the request lists fixed booking options with stated spends and projections),
  "option_conflicts": [["<option name>", "<option name>"]] (pairs that cannot both be bought, e.g. a bundle that overlaps standalone buys),
  "test_spec": {"min_media_per_arm_usd": <number or null>, "setup_fee_usd": <number or null>, "review_by": "<YYYY-MM-DD or null>", "result_date": "<YYYY-MM-DD or null>", "sample_per_arm": <int or null>},
  "notes": ["<short facts the writer should know, e.g. which limit note is signed vs provisional>"]}}

Tools:
""" + "\n".join(f"- {desc}" for _, desc in TOOLS.values())

WRITER_SYSTEM = """You write the client-facing parts of a campaign budget plan. The allocation and metrics are already fixed by the planner; never change amounts, ads or scopes. Use only numbers and IDs that appear in the evidence you are given.

Return one JSON object:
{"creative_recommendations": [{"ad_variant_id": "<ad ID or null for a new idea>", "element": "<the part of the creative>", "proposed_change": "<what to keep, edit or make>", "reference": "<exact timestamp window, image detail or line of copy>", "reason": "<evidence-backed reason>", "source_id": "<record ID that supports it>"}],
 "comparisons": [
   {"status": "analyzed", "comparison_id": "<ab-test ID>", "arms": ["arm_01", "arm_02"], "varied": ["<what actually differed>"], "held_fixed": ["<what stayed the same>"], "finding": "<both arms' primary and secondary results with counts, which met the limit, what is pending, and whether the test isolates a single element>"},
   {"status": "proposed", "comparison_id": null, "arms": ["<current>", "<variant>"], "varied": ["<one change>"], "held_fixed": ["<audience>", "<placement>", "<offer>", "..."], "decision_rule": "<switch only if the primary metric improves and the secondary stays within its limit after both arms settle>"}],
 "rationale": "<2 to 4 short plain sentences: what is funded and why, what was rejected and why (secondary limit, eligibility, pending data, creative requirement), and what would change the plan>",
 "evidence_notes": [{"source_id": "<record ID>", "detail": "<claim it supports>"}]}

Rules
- Include an analyzed comparison for each completed A/B test you were given that bears on the request. Credit a single element only when the design isolates it; if several things changed, say the result applies to the full ads.
- Include a proposed comparison only when the request asks for a test, a next step for a creative, or when more evidence would change the decision. Hold fixed the audience, placement, offer, CTA and spend per arm unless they are the change.
- Include creative recommendations only when the request is about creative, an opening, a timestamp, an edit, a peer idea or a new brief. Cite the exact timestamp window, image detail or copy line, and its source record.
- Each evidence_table row has planner_status. It is the truth about why a cell was or was not funded. Never give a different reason; for example, do not say an ad failed the secondary limit when its status says it passed every rule and ranked lower.
- The rationale's first sentence states what is funded, naming each funded ad ID, region and amount, or that nothing is funded.
- Keep sentences short and plain. No hyphenated asides, no em dashes, no marketing fluff.
"""


_EXAMPLES: Optional[str] = None


def style_examples(store: DataStore) -> str:
    """Two to three worked sample plans (language fields only) chosen by shape, used as style references.

    They come from the published sample file, never from the scored requests.
    """
    global _EXAMPLES
    if _EXAMPLES is not None:
        return _EXAMPLES
    import csv
    picked: list[dict] = []
    try:
        reqs = {r["case_id"]: r for r in store.load_requests("sample_marketing_requests.csv")}
        with open(store.paths.dataset / "sample_output.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        wants = [
            lambda cm, cr: {"analyzed", "proposed"} <= {c.get("status") for c in cm} and bool(cr),
            lambda cm, cr: any("estimated_cost_usd" in c for c in cm),
            lambda cm, cr: not cm and not cr,
        ]
        for want in wants:
            for r in rows:
                cm, cr = json.loads(r["comparisons_json"]), json.loads(r["creative_recommendations_json"])
                if want(cm, cr) and r["case_id"] not in {p["case_id"] for p in picked}:
                    picked.append({"case_id": r["case_id"], "question": reqs[r["case_id"]]["question"],
                                   "creative_recommendations": cr, "comparisons": cm, "rationale": r["rationale"]})
                    break
    except (OSError, KeyError, json.JSONDecodeError):
        picked = []
    _EXAMPLES = json.dumps(picked, ensure_ascii=False)
    return _EXAMPLES


# ------------------------------------------------------------------ overview
def overview(ctx: CaseContext) -> dict[str, Any]:
    req, store = ctx.req, ctx.store
    scopes = []
    for s in store.scopes_by_case.get(req["case_id"], []):
        scopes.append({k: s[k] for k in ("scope_id", "region", "audience", "channel", "device", "os", "language", "age_band", "eligible", "max_spend_usd")})
    cells = []
    for c in ctx.cells:
        row = cell_summary(c)
        lim, older = ad_limit(store, c.scope_id, c.ad_id, ctx.as_of)
        row["limit_in_force"] = None if lim is None else {"limit_id": lim["limit_id"], "max_spend_usd": lim["max_spend_usd"],
                                                         "remaining_capacity": lim["remaining_capacity"], "note": lim["reason"][:260]}
        fut = [r for r in store.future_limits(c.scope_id, ctx.as_of) if r["ad_id"] == c.ad_id]
        if fut:
            row["limits_not_yet_effective"] = [{"limit_id": r["limit_id"], "effective_on": r["effective_on"], "note": r["reason"][:160]} for r in fut]
        ad = store.ads.get(c.ad_id, {})
        row["creative"] = {"copy": (ad.get("ad_copy") or "")[:220], "cta": ad.get("cta"),
                           "media": [p.name for p in media_files(store.paths.dataset, ad.get("media_path"))]}
        wins = [(d["delivery_id"], played_window(ctx, d["delivery_id"])) for d in c.deliveries]
        wins = [f"{d}:{fmt_ms(w[0])}–{fmt_ms(w[1])}" for d, w in wins if w]
        if wins:
            row["video_segments_for"] = wins
        for k in ("outcome_reports", "secondary_reports", "notes"):
            row.pop(k, None)
        cells.append(row)
    c = ctx.constraints
    return {
        "request": {k: req[k] for k in ("case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
                                         "success_event", "outcome_value_usd", "incentive_cost_usd", "secondary_metric",
                                         "secondary_operator", "secondary_limit_pct")},
        "scopes": scopes,
        "cells": cells,
        "completed_ab_tests": ab_tests_for_case(ctx),
        "rules_read_from_text": {"min_outcomes": c.min_outcomes, "shared_caps": [vars(s) for s in c.shared_caps],
                                 "value_per_outcome": c.value_per_outcome, "single_block": c.single_block,
                                 "block_prices": {f"{k[0]}|{k[1]}": v for k, v in c.block_prices.items()},
                                 "required_creative": c.required_creative, "signed_creative_requirements": c.limit_requirements,
                                 "reference_delivery": c.reference_delivery,
                                 "test_media_per_arm": c.test.min_media_per_arm_usd, "test_setup_fee": c.test.setup_fee_usd},
    }


# -------------------------------------------------------------------- loop
def tool_loop(ctx: CaseContext) -> Optional[dict[str, Any]]:
    """Run the model-driven loop. Returns the model's `finish` block, or None."""
    base = json.dumps(overview(ctx), ensure_ascii=False, default=str)
    observations: list[str] = []
    calls_made: set[str] = set()
    for step in range(MAX_STEPS):
        user = (f"EVIDENCE OVERVIEW AT CUTOFF\n{base}\n\nTOOL RESULTS SO FAR\n" + ("\n".join(observations) or "(none)")
                + f"\n\nStep {step + 1} of {MAX_STEPS}. Choose tools or finish.")
        try:
            ans = ctx.llm.json_call(AGENT_SYSTEM, user, purpose="agent_step", max_tokens=1200)
        except LLMError as e:
            ctx.log("model_error", where="agent_step", error=str(e)[:300])
            return None
        ctx.log("model_turn", thought=str(ans.get("thought", ""))[:300],
                actions=ans.get("actions"), finished="finish" in ans)
        if isinstance(ans.get("finish"), dict):
            return ans["finish"]
        actions = ans.get("actions") or []
        if not isinstance(actions, list) or not actions:
            ctx.log("loop_stop", reason="model returned no actions and no finish")
            return None
        new = 0
        for a in actions[:3]:
            if not isinstance(a, dict):
                continue
            name, args = a.get("tool"), a.get("args") or {}
            sig = f"{name}:{json.dumps(args, sort_keys=True)}"
            if sig in calls_made:
                continue
            calls_made.add(sig)
            new += 1
            result = run_tool(ctx, str(name), args if isinstance(args, dict) else {})
            observations.append(f"{name}({json.dumps(args)}) -> {json.dumps(result, ensure_ascii=False, default=str)[:2500]}")
        if new == 0:
            ctx.log("loop_stop", reason="model repeated earlier calls")
            break
    # Step budget spent: ask once more for the finish block only.
    try:
        ans = ctx.llm.json_call(AGENT_SYSTEM, f"EVIDENCE OVERVIEW AT CUTOFF\n{base}\n\nTOOL RESULTS\n" + "\n".join(observations)
                                + "\n\nNo tool calls remain. Reply with the finish block now.", purpose="agent_finish", max_tokens=900)
        return ans.get("finish") if isinstance(ans.get("finish"), dict) else None
    except LLMError as e:
        ctx.log("model_error", where="agent_finish", error=str(e)[:300])
        return None


def scripted_loop(ctx: CaseContext) -> None:
    """Deterministic evidence gathering used when no model is available."""
    c = ctx.constraints
    for cid in ab_tests_for_case(ctx):
        run_tool(ctx, "get_ab_test", {"comparison_id": cid})
    if c.reference_delivery:
        run_tool(ctx, "get_reference_delivery", {"delivery_id": c.reference_delivery})
    if c.wants_peer_idea:
        run_tool(ctx, "get_peer_ads", {})
    if c.wants_creative:
        for cell in ctx.cells:
            if cell.eligible:
                for d in cell.deliveries:
                    if played_window(ctx, d["delivery_id"]):
                        run_tool(ctx, "get_video_segments", {"delivery_id": d["delivery_id"]})


# ------------------------------------------------------------ guardrails
def requirement_for(ctx: CaseContext, ad_id: str) -> Optional[str]:
    c = ctx.constraints
    parts = [x for x in (c.required_creative, c.limit_requirements.get(ad_id)) if x]
    return " ".join(parts) if parts else None


def enforce_creative_review(ctx: CaseContext, model_allowed: Optional[list[str]]) -> None:
    """Decide which ads satisfy a placement requirement, inspecting any the model skipped."""
    c = ctx.constraints
    candidates = sorted({cell.ad_id for cell in ctx.cells if cell.eligible and cell.ad_source == "campaign"})
    needs = {ad: requirement_for(ctx, ad) for ad in candidates}
    needs = {ad: q for ad, q in needs.items() if q}
    if not needs:
        return
    for ad, q in needs.items():
        if ad not in ctx.creative_checks:
            ctx.log("guardrail", rule="uninspected creative under a placement requirement", ad_id=ad)
            run_tool(ctx, "inspect_creative", {"ad_id": ad, "question": f"Does the creative as served satisfy this requirement? {q}"})
    verdicts = {ad: ctx.creative_checks.get(ad, {}).get("satisfies") for ad in needs}
    yes = [ad for ad, v in verdicts.items() if v is True]
    unknown = [ad for ad, v in verdicts.items() if v is None]
    if model_allowed is not None:
        model_allowed = [a for a in model_allowed if a in needs]
    if not yes and not unknown and len(needs) > 1:
        if same_asset(ctx, list(needs)):
            # Every candidate serves the same file in the same window, so the requirement cannot tell them
            # apart: it describes an edit to the shared asset (e.g. a crop), not a reason to drop one ad.
            yes = list(needs)
            ctx.log("guardrail", rule="requirement cannot distinguish ads sharing one asset; treated as an edit to apply",
                    ads=yes)
        elif c.required_creative:
            # The request names a creative; when vision rejects every ad, fall back to the ad whose own
            # file name and CTA match that name, if exactly one does.
            best = text_match(ctx, list(needs), needs)
            if len(best) == 1:
                yes = best
                ctx.log("guardrail", rule="vision rejected every ad; the named creative matched one ad by file name",
                        ads=best)
    if yes:
        allowed = yes
        if model_allowed is not None and set(model_allowed) != set(yes):
            c.disagreements.append(f"model allowed {model_allowed}; vision verdicts allow {yes}")
    elif unknown:
        allowed = model_allowed if model_allowed is not None else text_match(ctx, unknown, needs)
        ctx.log("guardrail", rule="vision gave no verdict; used " + ("model judgement" if model_allowed is not None else "copy and file-name match"),
                allowed=allowed)
    else:
        allowed = []
    untouched = [ad for ad in candidates if ad not in needs]
    c.allowed_ads = sorted(set(allowed) | set(untouched))


def same_asset(ctx: CaseContext, ads: list[str]) -> bool:
    """True when all ads serve the same media file and, for video, the same played window."""
    media = {ctx.store.ads.get(a, {}).get("media_path") for a in ads}
    if len(media) != 1 or not next(iter(media)):
        return False
    windows = set()
    for a in ads:
        w = None
        for cell in ctx.cells:
            if cell.ad_id == a and cell.eligible:
                for d in cell.deliveries:
                    w = played_window(ctx, d["delivery_id"]) or w
        windows.add(w)
    return len(windows) == 1


def text_match(ctx: CaseContext, ads: list[str], needs: dict[str, str]) -> list[str]:
    """Fallback when no vision verdict exists: prefer the ad whose copy and file name share most words with the requirement."""
    def words(s: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2}
    scores = {}
    for ad in ads:
        a = ctx.store.ads.get(ad, {})
        # File names describe the visual; the CTA is a hard placement field. Shared copy is
        # deliberately left out because near-identical captions make word overlap noisy.
        text = f"{a.get('media_path', '')} {a.get('cta', '')}".replace("-", " ")
        scores[ad] = len(words(needs[ad]) & words(text))
    top = max(scores.values()) if scores else 0
    best = [ad for ad, s in scores.items() if s == top]
    return best if top > 0 and len(best) < len(ads) else ads


def merge_finish(ctx: CaseContext, fin: Optional[dict[str, Any]]) -> Optional[list[str]]:
    """Fold the model's reading into the constraints; exact reads win on conflict. Returns model allowed_ads."""
    if not fin:
        return None
    c = ctx.constraints
    case_ads = {cell.ad_id for cell in ctx.cells}
    mo = fin.get("min_outcomes")
    if isinstance(mo, int) and mo >= 0:
        if c.min_outcomes is None:
            c.min_outcomes = mo
        elif mo != c.min_outcomes:
            c.disagreements.append(f"min_outcomes model={mo} text={c.min_outcomes}")
    sb = fin.get("single_block")
    if isinstance(sb, bool) and sb != c.single_block:
        c.disagreements.append(f"single_block model={sb} text={c.single_block}")
        if sb and not c.single_block and c.block_prices:
            c.single_block = True
    vpo = fin.get("value_per_outcome")
    if isinstance(vpo, dict):
        for ad, v in vpo.items():
            if ad in case_ads and isinstance(v, (int, float)):
                if ad in c.value_per_outcome and abs(c.value_per_outcome[ad] - v) > 1e-6:
                    c.disagreements.append(f"value {ad} model={v} text={c.value_per_outcome[ad]}")
                elif ad not in c.value_per_outcome and req_is_net(ctx) and stated_number(ctx, v):
                    c.value_per_outcome[ad] = float(v)
    caps = fin.get("shared_caps")
    if isinstance(caps, list) and not c.shared_caps:
        for sc in caps:
            if isinstance(sc, dict) and isinstance(sc.get("cap_usd"), (int, float)):
                ads = [a for a in sc.get("ads", []) if a in case_ads]
                if len(ads) >= 2 and 0 <= sc["cap_usd"] <= float(ctx.req["budget_usd"]) * 5:
                    c.shared_caps.append(SharedCap(ads, float(sc["cap_usd"]), ctx.as_of, "model"))
    rc = fin.get("required_creative")
    if (isinstance(rc, str) and rc.strip() and not c.required_creative and not c.limit_requirements
            and REQUIREMENT_WORDS.search(ctx.req["question"])):
        # A model-read requirement is accepted only when the request itself sets one; otherwise a
        # model's own idea of a "good" creative could silently block every ad (seen in case_38).
        c.required_creative = rc.strip()[:300]
    elif isinstance(rc, str) and rc.strip() and not c.required_creative and not c.limit_requirements:
        ctx.log("guardrail", rule="ignored a creative requirement the request does not state", proposed=rc[:200])
    ex = fin.get("exclude_scopes")
    if isinstance(ex, list):
        q = ctx.req["question"].lower()
        for sid in ex:
            scope = ctx.store.scope_by_id.get(str(sid))
            if scope and scope.get("case_id") == ctx.req["case_id"] and str(scope.get("region", "")).lower() in q:
                for cell in ctx.cells:
                    if cell.scope_id == sid and cell.eligible:
                        cell.scope = {**cell.scope, "max_spend_usd": 0.0}
                ctx.log("constraint", rule="scope closed by request", scope_id=sid)
    ts = fin.get("test_spec")
    if isinstance(ts, dict):
        t = c.test
        if t.min_media_per_arm_usd is None and stated_number(ctx, ts.get("min_media_per_arm_usd")):
            t.min_media_per_arm_usd = float(ts["min_media_per_arm_usd"])
        if t.setup_fee_usd is None and stated_number(ctx, ts.get("setup_fee_usd")):
            t.setup_fee_usd = float(ts["setup_fee_usd"])
        for k in ("review_by", "result_date"):
            v = ts.get(k)
            if isinstance(v, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", v):
                setattr(t, k, v)
        if isinstance(ts.get("sample_per_arm"), int) and ts["sample_per_arm"] > 0:
            t.sample_per_arm = ts["sample_per_arm"]
    fo = fin.get("fixed_options")
    if isinstance(fo, list) and fo:
        parsed = []
        for o in fo[:6]:
            if not isinstance(o, dict) or not isinstance(o.get("items"), list):
                continue
            items = []
            for it in o["items"]:
                if not isinstance(it, dict):
                    continue
                ad, sid, usd = it.get("ad_id"), it.get("scope_id"), it.get("usd")
                scope = ctx.store.scope_by_id.get(str(sid), {})
                if ad in case_ads and scope.get("case_id") == ctx.req["case_id"] and stated_number(ctx, usd):
                    items.append((ad, sid, float(usd)))
            if items and len(items) == len(o["items"]) and stated_number(ctx, o.get("projected_outcomes")):
                def num(k):
                    v = o.get(k)
                    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                parsed.append(FixedOption(str(o.get("name", f"option {len(parsed) + 1}"))[:60], items,
                                          float(o["projected_outcomes"]), num("projected_secondary_numerator"),
                                          num("projected_secondary_denominator")))
        if parsed:
            c.fixed_options = parsed
            conf = fin.get("option_conflicts")
            if isinstance(conf, list):
                c.option_conflicts = [(str(a), str(b)) for a, b in (x for x in conf if isinstance(x, list) and len(x) == 2)]
            ctx.log("constraint", rule="fixed booking options read from request", options=[vars(o) for o in parsed],
                    conflicts=c.option_conflicts)
    notes = fin.get("notes")
    if isinstance(notes, list):
        c.llm_notes = [str(n)[:240] for n in notes[:8]]
    allowed = fin.get("allowed_ads")
    return [a for a in allowed if a in case_ads] if isinstance(allowed, list) else None


def stated_number(ctx: CaseContext, v: Any) -> bool:
    """A number the model reads must appear in the request or a visible limit note, so it cannot be invented."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    text = ctx.req["question"] + " " + " ".join(r["reason"] for s in ctx.store.scopes_by_case.get(ctx.req["case_id"], [])
                                                for r in ctx.store.visible_limits(s["scope_id"], ctx.as_of))
    found = {float(x.replace(",", "")) for x in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}
    return float(v) in found


def req_is_net(ctx: CaseContext) -> bool:
    return ctx.req["objective"] == "net_value"


# --------------------------------------------------------------- writer
def writer_payload(ctx: CaseContext, p: Plan, ab_results: list[dict]) -> dict[str, Any]:
    funded = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in p.allocations}
    table = []
    for v in p.verdicts:
        row = cell_summary(v.cell)
        row.update({"funded_usd": funded.get((v.cell.scope_id, v.cell.ad_id)), "fundable": v.fundable,
                    "why_not": v.reasons, "room_usd": None if v.cap == float("inf") else v.cap})
        if v.projected_outcomes is not None:
            row["projected_outcomes"] = v.projected_outcomes
            row["projected_net_value_usd"] = v.projected_net
        row["planner_status"] = planner_status(v, p, funded, ctx.req["objective"])
        for k in ("funnel", "notes"):
            row.pop(k, None)
        table.append(row)
    segs = {}
    for t in ctx.trace:
        if t.get("kind") == "tool" and t.get("tool") == "get_video_segments":
            segs[t["args"].get("delivery_id")] = t["result_summary"]
    return {"request": {k: ctx.req[k] for k in ("case_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
                                                "success_event", "secondary_metric", "secondary_operator", "secondary_limit_pct")},
            "allocations": p.allocations, "unallocated_usd": p.unallocated, "plan_mode": p.mode,
            "chosen_fixed_options": p.chosen_options,
            "fixed_options": [vars(o) for o in ctx.constraints.fixed_options],
            "evidence_table": table, "ab_tests": ab_results, "video_segments": segs,
            "creative_checks": list(ctx.creative_checks.values()),
            "rules": {"min_outcomes": ctx.constraints.min_outcomes, "required_creative": ctx.constraints.required_creative,
                      "signed_creative_requirements": ctx.constraints.limit_requirements,
                      "allowed_ads": ctx.constraints.allowed_ads, "notes": ctx.constraints.llm_notes,
                      "test_budget": test_budget(ctx.constraints, p)},
            "brief_excerpt": ctx.store.brief(ctx.req["campaign_id"])[:1200]}


def planner_status(v, p: Plan, funded: dict, objective: str) -> str:
    """One plain sentence on why the planner did or did not fund this cell, so the writer never guesses."""
    key = (v.cell.scope_id, v.cell.ad_id)
    if key in funded:
        return f"FUNDED ${funded[key]}."
    if not v.fundable:
        return "NOT FUNDED: " + "; ".join(v.reasons) + "."
    if p.mode == "single_block" and v.projected_outcomes is not None:
        return (f"NOT FUNDED: fundable, but its block projects {v.projected_outcomes} outcomes"
                + (f" and ${v.projected_net} net" if v.projected_net is not None else "") + ", below the booked block.")
    metric = {"cost_per_outcome": "cost per outcome", "max_confirmed_outcomes": "outcomes per dollar",
              "net_value": "net value per dollar"}.get(objective, "the primary metric")
    better = [x for x in p.verdicts if (x.cell.scope_id, x.cell.ad_id) in funded and x.cell.scope_id == v.cell.scope_id]
    if better:
        b = better[0]
        if objective == "cost_per_outcome" and b.cell.cpo and v.cell.cpo:
            return (f"NOT FUNDED: passes every rule but ranks below {b.cell.ad_id} on {metric} "
                    f"(${v.cell.cpo:.2f} vs ${b.cell.cpo:.2f}), and the room went to {b.cell.ad_id}.")
        return f"NOT FUNDED: passes every rule but ranks below {b.cell.ad_id} on {metric}; the room went to {b.cell.ad_id}."
    return "NOT FUNDED: passes every rule but the budget ran out on higher-ranked cells."


def rationale_problems(text: str, p: Plan, ctx: CaseContext) -> list[str]:
    """The rationale must name every funded ad and must not tell the client to fund an unfunded one."""
    problems = []
    funded_ads = {a["ad_variant_id"] for a in p.allocations}
    for ad in funded_ads:
        if ad not in text:
            problems.append(f"rationale does not name funded {ad}")
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0] if text.strip() else ""
    case_ads = {c.ad_id for c in ctx.cells}
    named = set(re.findall(r"ad_\d+", first)) & case_ads
    if re.search(r"\b(fund|book|commit|put|reserve|allocate)", first, re.I) and named - funded_ads:
        problems.append(f"first sentence recommends {sorted(named - funded_ads)} which the plan does not fund")
    if not p.allocations and re.search(r"\bfund (ad_\d+)", first, re.I):
        problems.append("rationale funds an ad but the plan funds nothing")
    return problems


def test_budget(c: Constraints, p: Plan) -> Optional[dict[str, Any]]:
    """Cost of a proposed two-arm test against the balance left after rollout, computed in code."""
    t = c.test
    out: dict[str, Any] = {}
    if t.min_media_per_arm_usd is not None:
        cost = round(2 * t.min_media_per_arm_usd + (t.setup_fee_usd or 0.0), 2)
        cost = int(cost) if float(cost).is_integer() else cost
        out.update({"estimated_cost_usd": cost, "available_for_test_usd": p.unallocated,
                    "fits_budget": cost <= p.unallocated + 1e-9})
    if t.result_date and t.review_by:
        out["result_date"] = t.result_date
        out["fits_deadline"] = t.result_date <= t.review_by
    if t.sample_per_arm:
        out["sample_size_per_arm"] = t.sample_per_arm
    return out or None


def write_language(ctx: CaseContext, p: Plan, ab_results: list[dict]) -> dict[str, Any]:
    payload = writer_payload(ctx, p, ab_results)
    try:
        user = ("STYLE REFERENCES (worked plans for other requests; match their tone, length and structure, not their facts)\n"
                + style_examples(ctx.store) + "\n\nTHIS REQUEST\n" + json.dumps(payload, ensure_ascii=False, default=str))
        ans = ctx.llm.json_call(WRITER_SYSTEM, user, purpose="writer", max_tokens=1800)
        problems = rationale_problems(str(ans.get("rationale", "")), p, ctx)
        if problems:
            ctx.log("writer_check", problems=problems, action="one corrective retry")
            retry = (user + "\n\nYOUR PREVIOUS ANSWER CONTRADICTED THE FIXED PLAN: " + "; ".join(problems)
                     + ". Rewrite it so it matches the allocations and each cell's planner_status exactly.")
            try:
                ans2 = ctx.llm.json_call(WRITER_SYSTEM, retry, purpose="writer_retry", max_tokens=1800)
                if isinstance(ans2, dict):
                    ans = ans2
            except LLMError:
                pass
            problems = rationale_problems(str(ans.get("rationale", "")), p, ctx)
            if problems:
                ctx.log("writer_check", problems=problems, action="template rationale used")
                ans["rationale"] = template_language(ctx, p, ab_results)["rationale"]
        ctx.log("writer", path="model")
        return ans
    except LLMError as e:
        ctx.log("writer", path="template", error=str(e)[:200])
        return template_language(ctx, p, ab_results)


def wants_test_proposal(ctx: CaseContext) -> bool:
    """The request asks for a proposed test, or makes one conditional on a fact that holds."""
    c = ctx.constraints
    if c.test_only_if_zero_ad:
        cells = [x for x in ctx.cells if x.ad_id == c.test_only_if_zero_ad and x.eligible]
        return any(x.outcome_status == "confirmed" and x.outcomes == 0 for x in cells)
    return bool(re.search(r"propose|follow-up|next test|recommend a comparison|what to test|design a test", ctx.req["question"], re.I))


def template_language(ctx: CaseContext, p: Plan, ab_results: list[dict], force_proposal: bool = False) -> dict[str, Any]:
    """Deterministic wording used when no model is available."""
    req = ctx.req
    op, lim = req["secondary_operator"], req["secondary_limit_pct"]
    sec = pretty_metric(req["secondary_metric"])
    parts = []
    funded = []
    for a in p.allocations:
        v = next(x for x in p.verdicts if x.cell.ad_id == a["ad_variant_id"] and x.cell.scope_id == a["scope"]["scope_id"])
        cell = v.cell
        metric = (f"{money(round(cell.spend / cell.outcomes, 2))} per outcome" if req["objective"] == "cost_per_outcome"
                  else f"{cell.outcomes} confirmed outcomes on {money(cell.spend)}")
        funded.append(f"{money(a['allocation_usd'])} to {cell.ad_id} in {cell.scope.get('region')} ({metric}, {sec} {cell.sec_rate:.2f}%)")
    if funded:
        parts.append("Fund " + "; ".join(funded) + ".")
    else:
        parts.append("Fund nothing today because no eligible ad has settled evidence that passes the limits.")
    rejects = [v for v in p.verdicts if not v.fundable and v.cell.eligible and v.reasons][:2]
    for v in rejects:
        parts.append(f"{v.cell.ad_id} in {v.cell.scope.get('region')} is not funded: {v.reasons[0]}.")
    if p.unallocated > 0:
        parts.append(f"Leave {money(p.unallocated)} unallocated until more settled evidence or room exists.")
    comps = []
    for ab in ab_results:
        arms = ab["arms"]
        if len(arms) < 2:
            continue
        txt = []
        for a in arms:
            cpo = f"{money(a['cost_per_outcome'])} per outcome" if a.get("cost_per_outcome") is not None else f"outcome {a['outcome_status']}"
            sr = f"{a['secondary_rate_pct']}% {sec}" if a.get("secondary_rate_pct") is not None else f"{sec} {a['sec_status']}"
            txt.append(f"{a['arm_id']} ({', '.join(a['ads'])}) had {a['outcomes']} outcomes on {money(a['spend_usd'])}, {cpo}, {sr}")
        comps.append({"status": "analyzed", "comparison_id": ab["comparison_id"], "arms": [a["arm_id"] for a in arms],
                      "varied": [ab["design"].get("changed_element", "creative")[:140]],
                      "held_fixed": ["audience", "placement", "offer", "spend"],
                      "finding": "; ".join(txt) + f". The limit is {op} {lim}%."})
    c = ctx.constraints
    if force_proposal or re.search(r"propos|recommend .*test|follow-up|next test|test (?:a|one|the)|comparison", req["question"], re.I):
        base_ad = c.test_only_if_zero_ad or (p.allocations[0]["ad_variant_id"] if p.allocations else None)
        comps.append({"status": "proposed", "comparison_id": None,
                      "arms": [f"current {base_ad or 'creative'}", "single edited variant"],
                      "varied": ["one creative element named in the request"],
                      "held_fixed": ["audience", "placement", "offer", "CTA", "spend per arm"],
                      "decision_rule": f"Switch only if the variant improves {pretty_metric(req['objective'])} and {sec} stays {op} {lim}% after both arms settle."})
    creatives = []
    for t in ctx.trace:
        if t.get("kind") == "tool" and t.get("tool") == "get_video_segments":
            try:
                segs = json.loads(t["result_summary"]).get("segments", [])
            except json.JSONDecodeError:
                segs = []
            segs = [s for s in segs if s.get("cta_clicks_per_100_starts") is not None]
            if len(segs) >= 2:
                best = max(segs, key=lambda s: s["cta_clicks_per_100_starts"])
                d = t["args"]["delivery_id"]
                ad = ctx.store.delivery_by_id[d]["ad_id"]
                creatives.append({"ad_variant_id": ad, "element": "video opening", "reference": best["window"],
                                  "proposed_change": f"Test a cut that opens with the {best['window']} segment.",
                                  "reason": f"That window drew {best['cta_clicks_per_100_starts']} CTA clicks per 100 playbacks.",
                                  "source_id": best["segment_id"]})
                break
    return {"creative_recommendations": creatives, "comparisons": comps, "rationale": " ".join(parts), "evidence_notes": []}


# ----------------------------------------------------------------- entry
def run_case(store: DataStore, req: Row, llm: LLM) -> tuple[dict[str, Any], dict[str, Any]]:
    cells = build_cells(store, req)
    c = extract_rules(store, req)
    ctx = CaseContext(store, req, llm, cells, c)
    ctx.log("start", case_id=req["case_id"], as_of=req["as_of"], provider=llm.provider, model=llm.model, model_available=llm.available)
    run_tool(ctx, "get_brief", {})
    run_tool(ctx, "query_performance", {})
    problems = validate(c, req, {x.ad_id for x in cells})
    if problems:
        ctx.log("constraint_problems", problems=problems)

    if llm.available:
        fin = tool_loop(ctx)
        model_allowed = merge_finish(ctx, fin)
        ctx.log("finish", path="model" if fin else "model_failed", finish=fin)
        if fin is None:
            scripted_loop(ctx)
    else:
        scripted_loop(ctx)
        model_allowed = None
        ctx.log("finish", path="scripted")
    enforce_creative_review(ctx, model_allowed)
    problems = validate(c, req, {x.ad_id for x in cells})
    if problems:
        ctx.log("constraint_problems_after_merge", problems=problems)
    ctx.log("constraints", constraints=c.to_trace())

    p = make_plan(store, req, ctx.cells, c)
    ctx.log("plan", mode=p.mode, allocations=p.allocations, unallocated=p.unallocated,
            verdicts=[{"scope_id": v.cell.scope_id, "ad_id": v.cell.ad_id, "fundable": v.fundable, "reasons": v.reasons,
                       "cap": None if v.cap == float("inf") else v.cap} for v in p.verdicts])

    ab_ids = ab_tests_for_case(ctx)
    ab_results = [analyze_ab(ctx, cid) for cid in ab_ids]
    lang = write_language(ctx, p, ab_results)
    case_ads = {x.ad_id for x in cells} | {a for ab in ab_results for arm in ab["arms"] for a in arm["ads"]}
    creatives = validate_creatives(lang.get("creative_recommendations"), case_ads)
    for cr in creatives:
        if cr.get("source_id") and not valid_source(store, req, str(cr["source_id"])):
            cr.pop("source_id")  # the writer cited a payload section, not a record
    arm_ids = {ab["comparison_id"]: [a["arm_id"] for a in ab["arms"]] for ab in ab_results}
    comps = validate_comparisons(lang.get("comparisons"), set(ab_ids), arm_ids)
    if ab_results and not any(x["status"] == "analyzed" for x in comps):
        comps = [x for x in template_language(ctx, p, ab_results)["comparisons"] if x["status"] == "analyzed"] + comps
    if wants_test_proposal(ctx) and not any(x["status"] == "proposed" for x in comps):
        fallback = [x for x in template_language(ctx, p, ab_results, force_proposal=True)["comparisons"] if x["status"] == "proposed"]
        if fallback:
            ctx.log("guardrail", rule="request asks for a test but the writer proposed none; added the standard design")
            comps += fallback[:1]
    tb = test_budget(c, p)
    for comp in comps:
        if comp["status"] == "proposed" and tb:
            comp.update(tb)
    rationale = str(lang.get("rationale") or "").strip() or template_language(ctx, p, ab_results)["rationale"]
    rationale = re.sub(r"\s*[—–]\s*", ", ", rationale)

    seg_ids = sorted({x["source_id"] for x in creatives if str(x.get("source_id", "")).startswith("video-segment_")})
    extra = lang.get("evidence_notes") if isinstance(lang.get("evidence_notes"), list) else []
    extra += [{"source_id": x["source_id"], "detail": x.get("reason") or x["proposed_change"]} for x in creatives if x.get("source_id")]
    refs = evidence_refs(store, req, cells, c, p, extra, ab_results, seg_ids)

    row = {
        "case_id": req["case_id"],
        "allocations_json": compact(p.allocations),
        "unallocated_budget_usd": p.unallocated,
        "decision_metrics_json": compact(decision_metrics(req, cells, c, p)),
        "creative_recommendations_json": compact(creatives),
        "comparisons_json": compact(comps),
        "evidence_refs_json": compact(refs),
        "rationale": rationale,
    }
    ctx.log("output", creatives=len(creatives), comparisons=len(comps), refs=len(refs))
    trace = {"case_id": req["case_id"], "constraints": c.to_trace(), "steps": ctx.trace,
             "viewed_sources": sorted(ctx.viewed), "creative_checks": ctx.creative_checks}
    return row, trace
