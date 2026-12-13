"""Read-only access to the supplied campaign archive.

Every query that returns performance evidence takes the request cutoff (`as_of`)
and drops anything published after it. Cutoff filtering lives here, in one place,
so no tool or planner step can see a report that was not visible on the decision
date.
"""
from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

Row = dict[str, Any]


@dataclass(frozen=True)
class Paths:
    """Filesystem layout of the challenge checkout."""

    root: Path

    @property
    def dataset(self) -> Path:
        return self.root / "dataset"

    @property
    def media(self) -> Path:
        return self.dataset / "media"

    @property
    def briefs(self) -> Path:
        return self.dataset / "campaign_briefs"


class DataStore:
    """Loads every SQLite table once into memory and indexes it by join key.

    The archive is small (a few thousand rows per table), so in-memory indexes
    keep each tool call cheap and deterministic.
    """

    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        ds = paths.dataset
        self.scopes = self._table(ds / "case_scopes.sqlite", "case_scopes")
        self.deliveries = self._table(ds / "delivery_report.sqlite", "delivery_report")
        self.outcomes = self._table(ds / "outcome_reports.sqlite", "outcome_reports")
        self.secondary = self._table(ds / "secondary_reports.sqlite", "secondary_reports")
        self.limits = self._table(ds / "ad_limits.sqlite", "ad_limits")
        self.ads = {r["ad_id"]: r for r in self._table(ds / "ads.sqlite", "ads")}
        self.ab_rows = self._table(ds / "ab_tests.sqlite", "ab_tests")
        self.segments = self._table(ds / "video_segment_metrics.sqlite", "video_segment_metrics")

        self.scope_by_id = {s["scope_id"]: s for s in self.scopes}
        self.scopes_by_case: dict[str, list[Row]] = {}
        for s in self.scopes:
            if s["case_id"]:
                self.scopes_by_case.setdefault(s["case_id"], []).append(s)
        self.delivery_by_id = {d["delivery_id"]: d for d in self.deliveries}
        self.deliveries_by_scope = self._group(self.deliveries, "scope_id")
        self.outcomes_by_delivery = self._group(self.outcomes, "delivery_id")
        self.secondary_by_delivery = self._group(self.secondary, "delivery_id")
        self.limits_by_scope = self._group(self.limits, "scope_id")
        self.ab_by_delivery = self._group(self.ab_rows, "delivery_id")
        self.ab_by_comparison = self._group(self.ab_rows, "comparison_id")
        self.segments_by_delivery = self._group(self.segments, "delivery_id")

    @staticmethod
    def _table(path: Path, name: str) -> list[Row]:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(f'SELECT * FROM "{name}"')]
        finally:
            con.close()

    @staticmethod
    def _group(rows: list[Row], key: str) -> dict[str, list[Row]]:
        out: dict[str, list[Row]] = {}
        for r in rows:
            out.setdefault(r[key], []).append(r)
        return out

    # ------------------------------------------------------------------ requests
    def load_requests(self, filename: str) -> list[Row]:
        with open(self.paths.dataset / filename, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    @lru_cache(maxsize=64)
    def brief(self, campaign_id: str) -> str:
        """Return the campaign brief whose front matter names `campaign_id`."""
        for p in sorted(self.paths.briefs.glob("*.md")):
            text = p.read_text(encoding="utf-8")
            if campaign_id in text[:600]:
                return text
        return ""

    # ------------------------------------------------------------- cutoff views
    def visible_outcomes(self, delivery_id: str, as_of: str) -> list[Row]:
        return [r for r in self.outcomes_by_delivery.get(delivery_id, []) if r["reported_on"] <= as_of]

    def visible_secondary(self, delivery_id: str, as_of: str) -> list[Row]:
        return [r for r in self.secondary_by_delivery.get(delivery_id, []) if r["reported_on"] <= as_of]

    def visible_limits(self, scope_id: str, as_of: str) -> list[Row]:
        """Limits that are both published and in force at the cutoff."""
        return [
            r
            for r in self.limits_by_scope.get(scope_id, [])
            if r["reported_on"] <= as_of and r["effective_on"] <= as_of
        ]

    def future_limits(self, scope_id: str, as_of: str) -> list[Row]:
        """Limits that are published but not yet in force, kept for explanations."""
        return [
            r
            for r in self.limits_by_scope.get(scope_id, [])
            if r["reported_on"] <= as_of and r["effective_on"] > as_of
        ]

    def visible_deliveries(self, scope_id: str, as_of: str) -> list[Row]:
        return [d for d in self.deliveries_by_scope.get(scope_id, []) if d["delivery_date"] <= as_of]

    def visible_ab(self, delivery_id: str, as_of: str) -> list[Row]:
        return [r for r in self.ab_by_delivery.get(delivery_id, []) if r["reported_on"] <= as_of]

    def visible_segments(self, delivery_id: str, as_of: str) -> list[Row]:
        rows = [r for r in self.segments_by_delivery.get(delivery_id, []) if r["reported_on"] <= as_of]
        return sorted(rows, key=lambda r: r["segment_start_ms"])
