"""Per (scope, ad) performance evidence, computed only from records visible at the cutoff.

A `Cell` is one ad in one scope. Several deliveries of the same ad in the same
scope are pooled by summing spend, outcomes and the secondary counts, because
the reports are additive counts over disjoint deliveries. Every number keeps the
IDs of the records it came from so the writer can cite them and the evaluator
can re-derive them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .data import DataStore, Row


@dataclass
class OutcomeRead:
    """The latest visible qualifying-outcome report for one delivery."""

    status: str  # confirmed | pending | unavailable
    count: Optional[int]
    report_id: Optional[str]
    settles_on: Optional[str] = None
    definition: Optional[str] = None
    superseded: list[str] = field(default_factory=list)


@dataclass
class SecondaryRead:
    """The latest visible secondary-metric report for one delivery."""

    status: str  # confirmed | pending | unavailable
    numerator: Optional[int]
    denominator: Optional[int]
    report_id: Optional[str]
    window_days: Optional[int] = None
    settles_on: Optional[str] = None


@dataclass
class Cell:
    """Pooled evidence for one ad in one scope."""

    scope: Row
    ad_id: str
    ad_source: str
    deliveries: list[Row]
    spend: float
    outcomes: Optional[int]
    outcome_status: str
    outcome_reports: list[str]
    sec_num: Optional[int]
    sec_den: Optional[int]
    sec_status: str
    sec_reports: list[str]
    sec_settles_on: Optional[str]
    funnel: dict[str, int]
    notes: list[str] = field(default_factory=list)

    @property
    def scope_id(self) -> str:
        return self.scope["scope_id"]

    @property
    def eligible(self) -> bool:
        return self.scope.get("eligible") == 1

    @property
    def sec_rate(self) -> Optional[float]:
        if self.sec_status != "confirmed" or not self.sec_den:
            return None
        return 100.0 * self.sec_num / self.sec_den

    @property
    def cpo(self) -> Optional[float]:
        if self.outcome_status != "confirmed" or not self.outcomes:
            return None
        return self.spend / self.outcomes

    @property
    def outcomes_per_dollar(self) -> Optional[float]:
        if self.outcome_status != "confirmed" or self.outcomes is None or self.spend <= 0:
            return None
        return self.outcomes / self.spend

    def meets_limit(self, operator: str, limit: float) -> Optional[bool]:
        rate = self.sec_rate
        if rate is None:
            return None
        r = round(rate, 6)
        return r <= limit + 1e-9 if operator == "<=" else r >= limit - 1e-9


NON_QUALIFYING = re.compile(
    r"operational dashboard|dashboard export|dashboard placeholder|provisional|rolling \d+-day|includes repeated|"
    r"may appear more than once|session denominator|engaged sessions|partial export", re.I)


def non_qualifying(definition: Optional[str]) -> bool:
    """Reports whose own definition says they are not the signed qualifying count (dashboards, provisional rows)."""
    return bool(definition and NON_QUALIFYING.search(definition))


def read_outcome(store: DataStore, delivery_id: str, event: str, as_of: str) -> OutcomeRead:
    """Pick the newest visible report for the qualifying event.

    Later reports replace earlier snapshots (signed reviews, reconciliations), so
    the newest one at the cutoff is the decision value. A newest report with no
    count is still pending even if an older snapshot had a number.
    """
    rows = [r for r in store.visible_outcomes(delivery_id, as_of)
            if r["event"] == event and not non_qualifying(r["measurement_definition"])]
    if not rows:
        return OutcomeRead("unavailable", None, None)
    rows.sort(key=lambda r: (r["reported_on"], r["report_id"]))
    last = rows[-1]
    older = [r["report_id"] for r in rows[:-1]]
    if last["count"] is None:
        return OutcomeRead("pending", None, last["report_id"], last["settles_on"], last["measurement_definition"], older)
    return OutcomeRead("confirmed", int(last["count"]), last["report_id"], None, last["measurement_definition"], older)


def read_secondary(store: DataStore, delivery_id: str, metric: str, as_of: str,
                   latest_settled: bool = False) -> SecondaryRead:
    """Newest visible secondary report; with latest_settled, skip a pending newest row
    and use the newest settled one (only when the request says to)."""
    rows = [r for r in store.visible_secondary(delivery_id, as_of) if r["metric"] == metric]
    if not rows:
        return SecondaryRead("unavailable", None, None, None)
    rows.sort(key=lambda r: (r["reported_on"], r["report_id"]))
    if latest_settled:
        settled = [r for r in rows if r["numerator"] is not None]
        if settled:
            rows = settled
    last = rows[-1]
    if last["numerator"] is None:
        return SecondaryRead("pending", None, last["denominator"], last["report_id"], last["window_days"], last["settles_on"])
    if not last["denominator"]:
        return SecondaryRead("unavailable", last["numerator"], last["denominator"], last["report_id"], last["window_days"])
    return SecondaryRead("confirmed", int(last["numerator"]), int(last["denominator"]), last["report_id"], last["window_days"])


def build_cells(store: DataStore, req: Row, include_peers: bool = False) -> list[Cell]:
    latest_settled = request_uses_latest_settled_secondary(req["question"])
    """Build one pooled cell per (scope, ad) for every scope attached to the case."""
    case_id, as_of = req["case_id"], req["as_of"]
    event, metric = req["success_event"], req["secondary_metric"]
    cells: list[Cell] = []
    for scope in store.scopes_by_case.get(case_id, []):
        by_ad: dict[str, list[Row]] = {}
        for d in store.visible_deliveries(scope["scope_id"], as_of):
            by_ad.setdefault(d["ad_id"], []).append(d)
        for ad_id, dels in by_ad.items():
            ad = store.ads.get(ad_id, {})
            source = ad.get("ad_source", "campaign")
            if source != "campaign" and not include_peers:
                continue
            cells.append(_pool(store, scope, ad_id, source, dels, event, metric, as_of, latest_settled))
    return cells


def request_uses_latest_settled_secondary(question: str) -> bool:
    """The request explicitly allows the newest settled secondary snapshot while a newer review is pending."""
    return bool(re.search(r"settled historical secondary rate|latest published snapshot even if reconciliation is pending",
                          question, re.I))


def _pool(store: DataStore, scope: Row, ad_id: str, source: str, dels: list[Row],
          event: str, metric: str, as_of: str, latest_settled: bool = False) -> Cell:
    spend = 0.0
    outcomes = 0
    o_status = "confirmed"
    o_reports: list[str] = []
    num = den = 0
    s_status = "confirmed"
    s_reports: list[str] = []
    s_settle: Optional[str] = None
    funnel: dict[str, int] = {}
    notes: list[str] = []
    for d in sorted(dels, key=lambda x: x["delivery_id"]):
        spend += float(d["spend_usd"])
        o = read_outcome(store, d["delivery_id"], event, as_of)
        if o.report_id:
            o_reports.append(o.report_id)
        if o.status != "confirmed":
            o_status = _worse(o_status, o.status)
            if o.settles_on:
                notes.append(f"{o.report_id} pending until {o.settles_on}")
        else:
            outcomes += o.count or 0
        s = read_secondary(store, d["delivery_id"], metric, as_of, latest_settled)
        if s.report_id:
            s_reports.append(s.report_id)
        if s.status != "confirmed":
            s_status = _worse(s_status, s.status)
            s_settle = s.settles_on or s_settle
        else:
            num += s.numerator or 0
            den += s.denominator or 0
        for r in store.visible_outcomes(d["delivery_id"], as_of):
            if r["stage"] == "funnel" and r["count"] is not None and not r["measurement_definition"]:
                funnel[r["event"]] = funnel.get(r["event"], 0) + int(r["count"])
    return Cell(
        scope=scope, ad_id=ad_id, ad_source=source, deliveries=dels, spend=round(spend, 2),
        outcomes=outcomes if o_status == "confirmed" else None, outcome_status=o_status,
        outcome_reports=o_reports,
        sec_num=num if s_status == "confirmed" else None, sec_den=den if s_status == "confirmed" else None,
        sec_status=s_status, sec_reports=s_reports, sec_settles_on=s_settle, funnel=funnel, notes=notes,
    )


_RANK = {"confirmed": 0, "pending": 1, "unavailable": 2}


def _worse(a: str, b: str) -> str:
    return a if _RANK[a] >= _RANK[b] else b


def primary_value(cell: Cell, objective: str, value_per_outcome: Optional[float]) -> Optional[float]:
    """The primary metric as the client reads it (sample plans use these forms)."""
    if cell.outcome_status != "confirmed" or cell.outcomes is None:
        return None
    if objective == "cost_per_outcome":
        return round(cell.spend / cell.outcomes, 2) if cell.outcomes else None
    if objective == "max_confirmed_outcomes":
        return float(cell.outcomes)
    if objective == "net_value":
        if value_per_outcome is None:
            return None
        return round(cell.outcomes * value_per_outcome - cell.spend, 2)
    return None


def cell_summary(cell: Cell) -> dict[str, Any]:
    """Compact, model-friendly view of a cell for tool results."""
    s = cell.scope
    return {
        "scope_id": cell.scope_id,
        "region": s.get("region"),
        "audience": s.get("audience"),
        "channel": s.get("channel"),
        "device": s.get("device"),
        "os": s.get("os"),
        "language": s.get("language"),
        "age_band": s.get("age_band"),
        "eligible": cell.eligible,
        "scope_cap_usd": s.get("max_spend_usd"),
        "ad_id": cell.ad_id,
        "deliveries": [d["delivery_id"] for d in cell.deliveries],
        "spend_usd": cell.spend,
        "qualifying_outcomes": cell.outcomes,
        "outcome_status": cell.outcome_status,
        "cost_per_outcome": round(cell.cpo, 2) if cell.cpo is not None else None,
        "secondary": f"{cell.sec_num}/{cell.sec_den}" if cell.sec_status == "confirmed" else cell.sec_status,
        "secondary_rate_pct": round(cell.sec_rate, 2) if cell.sec_rate is not None else None,
        "secondary_settles_on": cell.sec_settles_on,
        "funnel": cell.funnel,
        "outcome_reports": cell.outcome_reports,
        "secondary_reports": cell.sec_reports,
        "notes": cell.notes,
    }
