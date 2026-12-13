"""Decision constraints for one request, from the question text and the limit notes.

Two extractors fill the same `Constraints` record:

* `extract_rules` reads the phrasings the archive uses for budget rules (shared
  caps, minimum outcome counts, signed block prices, signed contribution terms).
  These are contract numbers, so they are read exactly rather than paraphrased.
* The language model reads the whole request and returns the same fields plus
  anything the patterns do not cover (agent.py). `merge` keeps the exact values
  where both exist and records every disagreement in the trace.

Every value is validated against the case's real ad IDs and the request budget,
so a misread number cannot reach the planner silently.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .data import DataStore, Row

MONEY = r"\$?(\d+(?:,\d{3})*(?:\.\d+)?)"


@dataclass
class SharedCap:
    ads: list[str]
    cap_usd: float
    effective_on: str
    source: str


@dataclass
class TestSpec:
    """Feasibility inputs for a proposed comparison, when the request gives them."""

    min_media_per_arm_usd: Optional[float] = None
    setup_fee_usd: Optional[float] = None
    review_by: Optional[str] = None
    result_date: Optional[str] = None
    sample_per_arm: Optional[int] = None


@dataclass
class FixedOption:
    """A signed booking option stated in the request: fixed spends with projected counts."""

    name: str
    items: list[tuple[str, str, float]]  # (ad_id, scope_id, usd)
    projected_outcomes: Optional[float] = None
    projected_sec_num: Optional[float] = None
    projected_sec_den: Optional[float] = None


@dataclass
class Constraints:
    min_outcomes: Optional[int] = None
    shared_caps: list[SharedCap] = field(default_factory=list)
    value_per_outcome: dict[str, float] = field(default_factory=dict)  # by ad_id
    default_value_per_outcome: Optional[float] = None
    incentive_per_outcome: float = 0.0
    single_block: bool = False
    block_prices: dict[tuple[str, str], float] = field(default_factory=dict)  # (scope, ad) -> price
    projection_rounding: bool = False
    required_creative: Optional[str] = None
    allowed_ads: Optional[list[str]] = None  # set by creative review when a requirement exists
    test_only_if_zero_ad: Optional[str] = None
    reference_delivery: Optional[str] = None
    test: TestSpec = field(default_factory=TestSpec)
    wants_comparison: bool = False
    wants_creative: bool = False
    wants_peer_idea: bool = False
    settled_secondary_only: bool = False
    limit_requirements: dict[str, str] = field(default_factory=dict)  # ad_id -> signed creative requirement
    fixed_options: list[FixedOption] = field(default_factory=list)
    option_conflicts: list[tuple[str, str]] = field(default_factory=list)
    disagreements: list[str] = field(default_factory=list)
    llm_notes: list[str] = field(default_factory=list)

    def to_trace(self) -> dict[str, Any]:
        d = asdict(self)
        d["block_prices"] = {f"{k[0]}|{k[1]}": v for k, v in self.block_prices.items()}
        return d


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def extract_rules(store: DataStore, req: Row) -> Constraints:
    """Read the budget rules that the request and the visible limit notes state."""
    q = req["question"]
    as_of = req["as_of"]
    c = Constraints()

    m = re.search(r"[Rr]equire at least (\d+) confirmed outcomes", q)
    if m:
        c.min_outcomes = int(m.group(1))

    m = re.search(r"shared cap covers ((?:ad_\d+(?:,? and |, )?)+) together", q)
    if m:
        ads = re.findall(r"ad_\d+", m.group(1))
        best: Optional[tuple[str, float]] = None
        for dm in re.finditer(r"shared cap published and effective on (\d{4}-\d\d-\d\d) (?:was|is) " + MONEY, q):
            date, amt = dm.group(1), _num(dm.group(2))
            if date <= as_of and (best is None or date >= best[0]):
                best = (date, amt)
        if best:
            c.shared_caps.append(SharedCap(ads, best[1], best[0], "question"))

    m = re.search(
        r"signed contribution terms published and effective on (\d{4}-\d\d-\d\d) are " + MONEY
        + r" per qualifying \w+ for (ad_\d+) and " + MONEY + r" for (ad_\d+)", q)
    if m and m.group(1) <= as_of:
        c.value_per_outcome[m.group(3)] = _num(m.group(2))
        c.value_per_outcome[m.group(5)] = _num(m.group(4))

    if req.get("outcome_value_usd"):
        c.default_value_per_outcome = float(req["outcome_value_usd"])
    if req.get("incentive_cost_usd"):
        c.incentive_per_outcome = float(req["incentive_cost_usd"])

    if re.search(r"No partial blocks|at most one complete block|full-budget alternatives|Use at most one", q):
        c.single_block = True
    if re.search(r"round(?:ing)? (?:the projected count )?down", q, re.I):
        c.projection_rounding = True

    m = re.search(r"Placement approval requires the shipped creative to use (.+?)\.(?:\s|$)", q)
    if m:
        c.required_creative = m.group(1).strip()

    m = re.search(r"follow-up creative test for (ad_\d+) only if the current cohort has a settled count of zero", q)
    if m:
        c.test_only_if_zero_ad = m.group(1)

    m = re.search(r"Use (delivery_\d+) as the reference extract", q)
    if m:
        c.reference_delivery = m.group(1)

    m = re.search(r"at least " + MONEY + r" of media per arm(?: plus a one-time " + MONEY + r" setup fee)?", q)
    if m:
        c.test.min_media_per_arm_usd = _num(m.group(1))
        if m.group(2):
            c.test.setup_fee_usd = _num(m.group(2))

    if c.test.min_media_per_arm_usd is None:
        notes = " ".join(r["reason"] for s in store.scopes_by_case.get(req["case_id"], [])
                         for r in store.visible_limits(s["scope_id"], as_of))
        m = re.search(r"media floor is " + MONEY + r" for each arm(?: and the experiment readout setup is " + MONEY + r" once)?", notes)
        m = m or re.search(r"Media is " + MONEY + r" per arm(?: with no setup charge)?", notes)
        if m:
            c.test.min_media_per_arm_usd = _num(m.group(1))
            if m.lastindex and m.lastindex >= 2 and m.group(2):
                c.test.setup_fee_usd = _num(m.group(2))

    c.settled_secondary_only = "settled historical secondary rate" in q
    c.wants_comparison = bool(re.search(r"A/B|comparison|test|trial|arm", q, re.I))
    c.wants_creative = bool(re.search(r"creative|opening|timestamp|image detail|line of copy|edit|cut|brief", q, re.I))
    c.wants_peer_idea = bool(re.search(r"peer creative|Suggest one idea", q))

    _read_limit_notes(store, req, c)
    return c


def _read_limit_notes(store: DataStore, req: Row, c: Constraints) -> None:
    """Signed block prices, contribution terms and creative requirements in limit notes.

    Only limits in force at the cutoff count. Provisional and next-cycle notes are
    visible to the writer for explanation but never change the plan.
    """
    as_of = req["as_of"]
    for scope in store.scopes_by_case.get(req["case_id"], []):
        latest: dict[str, Row] = {}
        for lim in store.visible_limits(scope["scope_id"], as_of):
            prev = latest.get(lim["ad_id"])
            if prev is None or (lim["effective_on"], lim["reported_on"]) >= (prev["effective_on"], prev["reported_on"]):
                latest[lim["ad_id"]] = lim
        for ad_id, lim in latest.items():
            reason = lim["reason"] or ""
            if reason.startswith("Signed indivisible booking") and lim["max_spend_usd"] is not None:
                c.block_prices[(scope["scope_id"], ad_id)] = float(lim["max_spend_usd"])
            m = re.search(r"Contribution is " + MONEY + r" per qualifying", reason)
            if m:
                c.value_per_outcome.setdefault(ad_id, _num(m.group(1)))
                if lim["max_spend_usd"] is not None and "full" in reason:
                    c.block_prices[(scope["scope_id"], ad_id)] = float(lim["max_spend_usd"])
            req_text = creative_requirement(reason)
            if req_text:
                c.limit_requirements[ad_id] = req_text


_MONEY_ONLY = re.compile(
    r"^(Placement approval for this variant|Current signed spend clearance|Current approved ceiling|Approved local backup|"
    r"Signed indivisible booking|Signed account finance terms|Updated operations approval|Provisional allocation|"
    r"Next release for|Earlier provisional|Next allocation window|Revised placement clearance|Provisional clearance|"
    r"Signed Northeast rollout clearance|The available stock supports only|Both slots attach|Provisional accelerated quote|Next roster refresh|[A-Z][a-z]+ operations cleared up to)")
_CREATIVE_NOUN = re.compile(
    r"artwork|image|caption|button|\bCTA\b|video|footage|frame|shot|cup|card|tile|photo|cover|render|wording|copy|"
    r"headline|opening|visible|title|label|screen|\bcut\b|still|gallery|crop|hero|wrapper|overlay|presenter|proposition|"
    r"Learn More|Request a demo|edition|PDF", re.I)
_REQUIRE = re.compile(r"must|needs?|require|only|cannot|outside|\bkeep\b|\buse\b|start on|cleared|not approved|do not|"
                      r"excluded|insufficient|allowed|may carry|is for", re.I)
_BOILER = re.compile(r"Signed trafficking handoff for both trial variants in this placement\.\s*|"
                     r"Cross-check this unit against the same placement sign-off\.\s*")


def creative_requirement(note: str) -> Optional[str]:
    """Return the creative condition a limit note sets, or None for money-only notes.

    Placement sign-offs state what the served creative must show (a framing, a
    caption, a button). Those conditions decide which ad may be booked, so they are
    passed to the creative review instead of being treated as plain spend caps.
    """
    if not note or _MONEY_ONLY.match(note):
        return None
    if note.startswith("Signed placement clearance for the current rollout") and not _CREATIVE_NOUN.search(note.split(".", 1)[1] if "." in note else ""):
        return None
    if not (_CREATIVE_NOUN.search(note) and _REQUIRE.search(note)):
        return None
    if note.startswith("Signed placement clearance for the current rollout"):
        return None
    return _BOILER.sub("", note).strip() or None


def validate(c: Constraints, req: Row, case_ads: set[str]) -> list[str]:
    """Return a list of problems; an empty list means the record is usable."""
    problems: list[str] = []
    budget = float(req["budget_usd"])
    if c.min_outcomes is not None and not (0 <= c.min_outcomes <= 100000):
        problems.append(f"min_outcomes out of range: {c.min_outcomes}")
    for sc in c.shared_caps:
        if not set(sc.ads) <= case_ads:
            problems.append(f"shared cap names unknown ads {sc.ads}")
        if sc.cap_usd < 0:
            problems.append("negative shared cap")
    for ad, v in c.value_per_outcome.items():
        if ad not in case_ads:
            problems.append(f"value given for unknown ad {ad}")
        if not (-1000 <= v <= 100000):
            problems.append(f"value out of range for {ad}: {v}")
    for (scope, ad), p in c.block_prices.items():
        if p < 0 or p > budget * 10:
            problems.append(f"block price out of range {scope}/{ad}: {p}")
    if c.allowed_ads is not None and not set(c.allowed_ads) <= case_ads:
        problems.append(f"allowed_ads has unknown ads {c.allowed_ads}")
    return problems
