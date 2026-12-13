"""Turn pooled evidence and constraints into a budget allocation.

The planner is deterministic on purpose: budget arithmetic, eligibility and the
secondary limit are rule-shaped and safety-critical, so they live in code where
a prompt edit cannot silently change them. The model decides what evidence to
gather and which creative satisfies a placement requirement; this module decides
how much money each funded cell gets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .constraints import Constraints
from .data import DataStore, Row
from .metrics import Cell

INF = float("inf")


@dataclass
class Verdict:
    """Why a cell was or was not funded. Kept for the rationale and the evaluator."""

    cell: Cell
    fundable: bool
    reasons: list[str] = field(default_factory=list)
    cap: float = 0.0
    score: Optional[float] = None
    limit_ids: list[str] = field(default_factory=list)
    projected_outcomes: Optional[int] = None
    projected_net: Optional[float] = None


@dataclass
class Plan:
    allocations: list[dict]
    unallocated: float
    verdicts: list[Verdict]
    mode: str
    chosen_options: list[str] = field(default_factory=list)


def ad_limit(store: DataStore, scope_id: str, ad_id: str, as_of: str) -> tuple[Optional[Row], list[Row]]:
    """The limit row in force at the cutoff for this ad and scope, plus the ones it replaced."""
    rows = [r for r in store.visible_limits(scope_id, as_of) if r["ad_id"] == ad_id]
    if not rows:
        return None, []
    rows.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
    return rows[-1], rows[:-1]


def value_for(c: Constraints, ad_id: str) -> Optional[float]:
    v = c.value_per_outcome.get(ad_id, c.default_value_per_outcome)
    if v is None:
        return None
    return v - (c.incentive_per_outcome or 0.0)


def judge(store: DataStore, req: Row, cells: list[Cell], c: Constraints) -> list[Verdict]:
    """Decide fundability and spending room for every cell."""
    op, limit = req["secondary_operator"], float(req["secondary_limit_pct"])
    objective, as_of = req["objective"], req["as_of"]
    out: list[Verdict] = []
    for cell in cells:
        v = Verdict(cell, True)
        if not cell.eligible:
            v.fundable = False
            v.reasons.append("scope is not eligible for booking")
        scope_cap = cell.scope.get("max_spend_usd")
        cap = INF if scope_cap is None else float(scope_cap)
        if cell.eligible and scope_cap is not None and scope_cap <= 0:
            v.fundable = False
            v.reasons.append("scope has no remaining spend room")
        lim, _ = ad_limit(store, cell.scope_id, cell.ad_id, as_of)
        if lim is not None:
            v.limit_ids.append(lim["limit_id"])
            if lim["max_spend_usd"] is not None:
                cap = min(cap, float(lim["max_spend_usd"]))
            if lim["remaining_capacity"] == 0 or (lim["max_spend_usd"] is not None and lim["max_spend_usd"] <= 0):
                v.fundable = False
                v.reasons.append(f"{lim['limit_id']} leaves no spend room")
        v.cap = cap
        if cell.ad_source != "campaign":
            v.fundable = False
            v.reasons.append("peer ad is a benchmark only")
        if cell.outcome_status != "confirmed":
            v.fundable = False
            v.reasons.append(f"qualifying outcome is {cell.outcome_status} at the cutoff")
        elif not cell.outcomes:
            v.fundable = False
            v.reasons.append("settled qualifying count is zero")
        if c.min_outcomes is not None and (cell.outcomes or 0) < c.min_outcomes:
            v.fundable = False
            v.reasons.append(f"fewer than {c.min_outcomes} confirmed outcomes")
        meets = cell.meets_limit(op, limit)
        if meets is None:
            v.fundable = False
            v.reasons.append(f"secondary metric is {cell.sec_status} so the limit cannot be checked")
        elif not meets:
            v.fundable = False
            v.reasons.append(f"secondary rate {cell.sec_rate:.2f}% fails {op} {limit:g}%")
        if c.allowed_ads is not None and cell.ad_id not in c.allowed_ads:
            v.fundable = False
            v.reasons.append("creative does not satisfy the placement requirement")
        if c.single_block and (cell.scope_id, cell.ad_id) not in c.block_prices and c.block_prices:
            v.fundable = False
            v.reasons.append("no signed block quote for this ad and scope")
        v.score = _score(cell, objective, c)
        if objective == "net_value" and v.score is not None and v.score <= 0 and not c.single_block:
            v.fundable = False
            v.reasons.append("net value is not positive")
        if v.score is None and v.fundable:
            v.fundable = False
            v.reasons.append("primary metric cannot be computed")
        out.append(v)
    return out


def _score(cell: Cell, objective: str, c: Constraints) -> Optional[float]:
    """Higher is better. Cost per outcome is negated so all objectives sort the same way."""
    if cell.outcome_status != "confirmed" or not cell.outcomes or cell.spend <= 0:
        return None
    if objective == "cost_per_outcome":
        return -cell.spend / cell.outcomes
    if objective == "max_confirmed_outcomes":
        return cell.outcomes / cell.spend
    if objective == "net_value":
        val = value_for(c, cell.ad_id)
        if val is None:
            return None
        return (cell.outcomes * val - cell.spend) / cell.spend
    return None


def plan(store: DataStore, req: Row, cells: list[Cell], c: Constraints) -> Plan:
    verdicts = judge(store, req, cells, c)
    budget = float(req["budget_usd"])
    if c.fixed_options:
        return _plan_options(store, req, verdicts, c, budget)
    if c.single_block:
        return _plan_block(req, verdicts, c, budget)
    return _plan_greedy(verdicts, c, budget)


def _plan_options(store: DataStore, req: Row, verdicts: list[Verdict], c: Constraints, budget: float) -> Plan:
    """Choose the best feasible set of fixed booking options stated in the request.

    Every subset of options is tried (each option at most once, conflicting options
    never together). A subset is feasible when its total fits the budget, every
    line fits its scope cap, in-force ad limit and shared caps, every booked ad and
    scope is eligible, and the combined projected secondary rate passes the limit.
    The best subset has the most projected outcomes (or the lowest projected cost
    per outcome for a cost objective), then the lower spend.
    """
    from itertools import combinations
    op, limit = req["secondary_operator"], float(req["secondary_limit_pct"])
    by_cell = {(v.cell.scope_id, v.cell.ad_id): v for v in verdicts}
    names = [o.name for o in c.fixed_options]
    conflicts = {frozenset(x) for x in c.option_conflicts}
    best, best_key = None, None
    for k in range(1, len(c.fixed_options) + 1):
        for combo in combinations(c.fixed_options, k):
            if any(frozenset((a.name, b.name)) in conflicts for a, b in combinations(combo, 2)):
                continue
            lines: dict[tuple[str, str], float] = {}
            for o in combo:
                for ad, sid, usd in o.items:
                    lines[(sid, ad)] = lines.get((sid, ad), 0.0) + usd
            total = sum(lines.values())
            if total > budget + 1e-9:
                continue
            ok = True
            scope_use: dict[str, float] = {}
            for (sid, ad), usd in lines.items():
                v = by_cell.get((sid, ad))
                scope = store.scope_by_id.get(sid, {})
                if scope.get("eligible") != 1 or (v is not None and usd > v.cap + 1e-9):
                    ok = False
                scope_use[sid] = scope_use.get(sid, 0.0) + usd
                lim, _ = ad_limit(store, sid, ad, req["as_of"])
                if lim is not None and lim["max_spend_usd"] is not None and usd > lim["max_spend_usd"] + 1e-9:
                    ok = False
            for sid, used in scope_use.items():
                cap = store.scope_by_id.get(sid, {}).get("max_spend_usd")
                if cap is not None and used > cap + 1e-9:
                    ok = False
            for sc in c.shared_caps:
                if sum(u for (sid, ad), u in lines.items() if ad in sc.ads) > sc.cap_usd + 1e-9:
                    ok = False
            nums = [o.projected_sec_num for o in combo]
            dens = [o.projected_sec_den for o in combo]
            if all(x is not None for x in nums + dens) and sum(dens) > 0:
                rate = 100.0 * sum(nums) / sum(dens)
                if (op == "<=" and rate > limit + 1e-9) or (op == ">=" and rate < limit - 1e-9):
                    ok = False
            outs = sum(o.projected_outcomes or 0 for o in combo)
            if not ok or outs <= 0:
                continue
            key = (-(total / outs), -total) if req["objective"] == "cost_per_outcome" else (outs, -total)
            if best_key is None or key > best_key:
                best, best_key = (combo, lines), key
    allocations: list[dict] = []
    remaining = budget
    if best is not None:
        for (sid, ad), usd in best[1].items():
            amt = _money(usd)
            allocations.append({"ad_variant_id": ad, "scope": {"scope_id": sid}, "allocation_usd": amt})
            remaining -= amt
    plan = Plan(allocations, _money(remaining), verdicts, "fixed_options")
    plan.chosen_options = [o.name for o in best[0]] if best else []
    return plan


def _plan_greedy(verdicts: list[Verdict], c: Constraints, budget: float) -> Plan:
    """Fill the best fundable cells first, inside scope, ad and shared caps."""
    order = sorted((v for v in verdicts if v.fundable), key=lambda v: (-v.score, v.cell.scope_id, v.cell.ad_id))
    room: dict[str, float] = {}
    shared_left = [sc.cap_usd for sc in c.shared_caps]
    remaining = budget
    allocations: list[dict] = []
    for v in order:
        sid = v.cell.scope_id
        scope_cap = v.cell.scope.get("max_spend_usd")
        room.setdefault(sid, INF if scope_cap is None else float(scope_cap))
        amount = min(v.cap, room[sid], remaining)
        for i, sc in enumerate(c.shared_caps):
            if v.cell.ad_id in sc.ads:
                amount = min(amount, shared_left[i])
        amount = _money(amount)
        if amount <= 0:
            continue
        allocations.append({"ad_variant_id": v.cell.ad_id, "scope": {"scope_id": sid}, "allocation_usd": amount})
        room[sid] -= amount
        remaining -= amount
        for i, sc in enumerate(c.shared_caps):
            if v.cell.ad_id in sc.ads:
                shared_left[i] -= amount
    return Plan(allocations, _money(remaining), verdicts, "greedy")


def _plan_block(req: Row, verdicts: list[Verdict], c: Constraints, budget: float) -> Plan:
    """Book at most one indivisible block, ranked by projected whole outcomes or net value."""
    objective = req["objective"]
    best: Optional[Verdict] = None
    best_key: Optional[tuple] = None
    for v in verdicts:
        price = c.block_prices.get((v.cell.scope_id, v.cell.ad_id))
        if price is None and not c.block_prices:
            price = min(v.cap, budget) if v.cap != INF else budget
        if price is None or v.cell.outcomes is None or v.cell.spend <= 0:
            continue
        projected = v.cell.outcomes * price / v.cell.spend
        projected_whole = math.floor(projected + 1e-9)
        v.projected_outcomes = projected_whole
        val = value_for(c, v.cell.ad_id)
        if val is not None:
            v.projected_net = round(projected_whole * val - price, 2)
        if not v.fundable or price > budget + 1e-9:
            continue
        if objective == "net_value":
            if v.projected_net is None or v.projected_net <= 0:
                v.reasons.append("projected net value is not positive")
                continue
            key = (v.projected_net, projected_whole)
        elif objective == "max_confirmed_outcomes":
            key = (projected_whole, -price)
        else:
            key = (-(price / projected_whole) if projected_whole else -INF, projected_whole)
        if best_key is None or key > best_key:
            best, best_key = v, key
    allocations: list[dict] = []
    remaining = budget
    if best is not None:
        price = c.block_prices.get((best.cell.scope_id, best.cell.ad_id))
        if price is None:
            price = min(best.cap, budget)
        price = _money(price)
        allocations.append({"ad_variant_id": best.cell.ad_id, "scope": {"scope_id": best.cell.scope_id}, "allocation_usd": price})
        remaining -= price
    return Plan(allocations, _money(remaining), verdicts, "single_block")


def _money(x: float) -> float:
    """Whole dollars stay integers in the CSV; cents are kept to two places."""
    if x == INF:
        return x
    r = round(x + 0.0, 2)
    return int(r) if float(r).is_integer() else r
