"""Deterministic session-balanced weights over the M1A anchored training view.

The input is an :class:`AnchoredTrainingView`, never raw evidence.  Outcomes
are retained only for diagnostic reporting and are structurally excluded from
coverage classification and weight allocation.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Iterable

from ..labels.contracts import LabelOutcome, LabelSide
from .anchored_view import ANCHOR_VIEW_SCHEMA_VERSION, AnchoredTrainingRow, AnchoredTrainingView

WEIGHTED_VIEW_SCHEMA_VERSION = "iv2-session-weighted-training-view-v1"


class SessionWeightingError(ValueError):
    """Raised when an M1A anchored view cannot form safe session weights."""


class SessionCoverageState(StrEnum):
    SUBSTANTIVE = "SUBSTANTIVE"
    SPARSE = "SPARSE"


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class SessionBalanceConfig:
    """Coverage and sparse-influence policy, independent of outcomes and models."""

    minimum_substantive_anchor_count: int = 100
    minimum_substantive_duration_seconds: float = 900.0
    temporal_coverage_bucket_seconds: float = 300.0
    minimum_temporal_coverage_ratio: float = 0.50
    sparse_session_influence_fraction: float = 0.25
    sparse_max_effective_anchor_weight: float = 10.0

    def __post_init__(self) -> None:
        if self.minimum_substantive_anchor_count < 1:
            raise SessionWeightingError("minimum_substantive_anchor_count must be positive")
        if self.minimum_substantive_duration_seconds <= 0:
            raise SessionWeightingError("minimum_substantive_duration_seconds must be positive")
        if self.temporal_coverage_bucket_seconds <= 0:
            raise SessionWeightingError("temporal_coverage_bucket_seconds must be positive")
        if not 0 < self.minimum_temporal_coverage_ratio <= 1:
            raise SessionWeightingError("minimum_temporal_coverage_ratio must be in (0, 1]")
        if not 0 < self.sparse_session_influence_fraction <= 1:
            raise SessionWeightingError("sparse_session_influence_fraction must be in (0, 1]")
        if self.sparse_max_effective_anchor_weight < 1:
            raise SessionWeightingError("sparse_max_effective_anchor_weight must be at least 1")

    def to_dict(self) -> dict[str, object]:
        return {
            "minimum_substantive_anchor_count": self.minimum_substantive_anchor_count,
            "minimum_substantive_duration_seconds": self.minimum_substantive_duration_seconds,
            "temporal_coverage_bucket_seconds": self.temporal_coverage_bucket_seconds,
            "minimum_temporal_coverage_ratio": self.minimum_temporal_coverage_ratio,
            "sparse_session_influence_fraction": self.sparse_session_influence_fraction,
            "sparse_max_effective_anchor_weight": self.sparse_max_effective_anchor_weight,
        }


@dataclass(frozen=True, slots=True)
class _CoverageMetrics:
    session_id: str
    anchor_count: int
    duration_seconds: float
    median_anchor_spacing_seconds: float | None
    occupied_temporal_bucket_count: int
    temporal_span_bucket_count: int
    temporal_coverage_ratio: float
    coverage_state: SessionCoverageState


@dataclass(frozen=True, slots=True)
class WeightedTrainingAnchor:
    """Traceable M1A anchor with a deterministic future-training weight."""

    anchor: AnchoredTrainingRow
    session_weight: float
    effective_sample_weight: float
    session_coverage_state: SessionCoverageState

    def __post_init__(self) -> None:
        if not math.isfinite(self.session_weight) or self.session_weight <= 0:
            raise SessionWeightingError("session_weight must be finite and positive")
        if not math.isfinite(self.effective_sample_weight) or self.effective_sample_weight <= 0:
            raise SessionWeightingError("effective_sample_weight must be finite and positive")

    @property
    def source(self):
        """Expose the original M1A source identity without duplicating it."""
        return self.anchor.source

    def to_dict(self) -> dict[str, object]:
        return {
            "anchor": self.anchor.to_dict(),
            "session_weight": self.session_weight,
            "effective_sample_weight": self.effective_sample_weight,
            "session_coverage_state": self.session_coverage_state.value,
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


@dataclass(frozen=True, slots=True)
class SessionWeightAudit:
    session_id: str
    anchor_count: int
    naive_share_pct: float
    effective_session_duration_seconds: float
    median_anchor_spacing_seconds: float | None
    occupied_temporal_bucket_count: int
    temporal_span_bucket_count: int
    temporal_coverage_ratio: float
    coverage_state: SessionCoverageState
    long_finalized_outcome_count: int
    short_finalized_outcome_count: int
    long_tp_count: int
    long_sl_count: int
    short_tp_count: int
    short_sl_count: int
    session_weight: float
    total_effective_weight: float
    balanced_share_pct: float
    min_anchor_weight: float
    mean_anchor_weight: float
    max_anchor_weight: float

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "anchor_count": self.anchor_count,
            "naive_share_pct": self.naive_share_pct,
            "effective_session_duration_seconds": self.effective_session_duration_seconds,
            "median_anchor_spacing_seconds": self.median_anchor_spacing_seconds,
            "occupied_temporal_bucket_count": self.occupied_temporal_bucket_count,
            "temporal_span_bucket_count": self.temporal_span_bucket_count,
            "temporal_coverage_ratio": self.temporal_coverage_ratio,
            "coverage_state": self.coverage_state.value,
            "long_finalized_outcome_count": self.long_finalized_outcome_count,
            "short_finalized_outcome_count": self.short_finalized_outcome_count,
            "long_tp_count": self.long_tp_count,
            "long_sl_count": self.long_sl_count,
            "short_tp_count": self.short_tp_count,
            "short_sl_count": self.short_sl_count,
            "session_weight": self.session_weight,
            "total_effective_weight": self.total_effective_weight,
            "balanced_share_pct": self.balanced_share_pct,
            "min_anchor_weight": self.min_anchor_weight,
            "mean_anchor_weight": self.mean_anchor_weight,
            "max_anchor_weight": self.max_anchor_weight,
        }


@dataclass(frozen=True, slots=True)
class SessionWeightedTrainingView:
    schema_version: str
    anchor_view_schema_version: str
    config: SessionBalanceConfig
    rows: tuple[WeightedTrainingAnchor, ...]
    session_audits: tuple[SessionWeightAudit, ...]

    @property
    def total_effective_weight(self) -> float:
        return sum(row.effective_sample_weight for row in self.rows)

    @property
    def weight_mean(self) -> float | None:
        return self.total_effective_weight / len(self.rows) if self.rows else None

    def rows_for_directional_side(self, side: LabelSide) -> tuple[WeightedTrainingAnchor, ...]:
        """Future Directional Core consumers can select one side without reweighting."""
        return tuple(
            row
            for row in self.rows
            if (row.anchor.long_outcome if side is LabelSide.LONG else row.anchor.short_outcome)
            is not None
        )

    def rows_for_confidence(self) -> tuple[WeightedTrainingAnchor, ...]:
        """Future confidence consumers receive M1A traceability and unchanged weights."""
        return tuple(
            row
            for row in self.rows
            if row.anchor.long_outcome is not None or row.anchor.short_outcome is not None
        )

    def to_dict(self) -> dict[str, object]:
        weights = [row.effective_sample_weight for row in self.rows]
        return {
            "schema_version": self.schema_version,
            "anchor_view_schema_version": self.anchor_view_schema_version,
            "config": self.config.to_dict(),
            "anchored_rows": len(self.rows),
            "total_effective_weight": self.total_effective_weight,
            "weight_mean": self.weight_mean,
            "weight_p50": _percentile(weights, 50),
            "weight_p95": _percentile(weights, 95),
            "weight_max": max(weights) if weights else None,
            "session_audits": [audit.to_dict() for audit in self.session_audits],
            "rows": [row.to_dict() for row in self.rows],
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


def build_session_weighted_training_view(
    anchor_view: AnchoredTrainingView,
    *,
    config: SessionBalanceConfig = SessionBalanceConfig(),
) -> SessionWeightedTrainingView:
    """Weight an M1A view only from session coverage, never labels or predictions."""
    if anchor_view.schema_version != ANCHOR_VIEW_SCHEMA_VERSION:
        raise SessionWeightingError("session weighting requires an M1A anchored training view")
    if not anchor_view.rows:
        raise SessionWeightingError("session weighting requires at least one M1A anchor")
    grouped: dict[str, list[AnchoredTrainingRow]] = defaultdict(list)
    for anchor in anchor_view.rows:
        grouped[anchor.source.session_id].append(anchor)
    coverage = {
        session_id: _coverage_metrics(session_id, rows, config)
        for session_id, rows in sorted(grouped.items())
    }
    session_weights = _allocate_session_weights(coverage.values(), config)
    weighted_rows = tuple(
        WeightedTrainingAnchor(
            anchor,
            session_weights[anchor.source.session_id],
            session_weights[anchor.source.session_id]
            / coverage[anchor.source.session_id].anchor_count,
            coverage[anchor.source.session_id].coverage_state,
        )
        for anchor in anchor_view.rows
    )
    audits = tuple(
        _session_audit(
            metrics,
            grouped[session_id],
            session_weights[session_id],
            weighted_rows,
        )
        for session_id, metrics in sorted(coverage.items())
    )
    return SessionWeightedTrainingView(
        WEIGHTED_VIEW_SCHEMA_VERSION,
        anchor_view.schema_version,
        config,
        weighted_rows,
        audits,
    )


def _coverage_metrics(
    session_id: str, rows: list[AnchoredTrainingRow], config: SessionBalanceConfig
) -> _CoverageMetrics:
    timestamps = [row.source.timestamp_utc for row in rows]
    if timestamps != sorted(timestamps):
        raise SessionWeightingError("M1A anchor rows must remain chronological within a session")
    duration = (timestamps[-1] - timestamps[0]).total_seconds() if len(timestamps) > 1 else 0.0
    bucket_indices = [
        int(timestamp.timestamp() // config.temporal_coverage_bucket_seconds)
        for timestamp in timestamps
    ]
    occupied = len(set(bucket_indices))
    span = max(bucket_indices) - min(bucket_indices) + 1
    temporal_coverage = occupied / span
    state = (
        SessionCoverageState.SUBSTANTIVE
        if len(rows) >= config.minimum_substantive_anchor_count
        and duration >= config.minimum_substantive_duration_seconds
        and temporal_coverage >= config.minimum_temporal_coverage_ratio
        else SessionCoverageState.SPARSE
    )
    return _CoverageMetrics(
        session_id,
        len(rows),
        duration,
        _median_spacing(timestamps),
        occupied,
        span,
        temporal_coverage,
        state,
    )


def _allocate_session_weights(
    coverage: Iterable[_CoverageMetrics], config: SessionBalanceConfig
) -> dict[str, float]:
    """Allocate total mass equal to anchor count, capping sparse individual weights."""
    metrics = tuple(sorted(coverage, key=lambda item: item.session_id))
    total_anchors = sum(item.anchor_count for item in metrics)
    remaining = list(metrics)
    remaining_mass = float(total_anchors)
    weights: dict[str, float] = {}
    while remaining:
        basis = sum(
            1.0
            if item.coverage_state is SessionCoverageState.SUBSTANTIVE
            else config.sparse_session_influence_fraction
            for item in remaining
        )
        scale = remaining_mass / basis
        capped = [
            item
            for item in remaining
            if item.coverage_state is SessionCoverageState.SPARSE
            and config.sparse_session_influence_fraction * scale
            > item.anchor_count * config.sparse_max_effective_anchor_weight
        ]
        if not capped:
            weights.update(
                {
                    item.session_id: scale
                    * (
                        1.0
                        if item.coverage_state is SessionCoverageState.SUBSTANTIVE
                        else config.sparse_session_influence_fraction
                    )
                    for item in remaining
                }
            )
            break
        for item in capped:
            cap = item.anchor_count * config.sparse_max_effective_anchor_weight
            weights[item.session_id] = cap
            remaining_mass -= cap
            remaining.remove(item)
    return weights


def _session_audit(
    metrics: _CoverageMetrics,
    anchors: list[AnchoredTrainingRow],
    session_weight: float,
    rows: tuple[WeightedTrainingAnchor, ...],
) -> SessionWeightAudit:
    session_rows = [row for row in rows if row.source.session_id == metrics.session_id]
    weights = [row.effective_sample_weight for row in session_rows]
    long_outcomes = [row.long_outcome for row in anchors if row.long_outcome is not None]
    short_outcomes = [row.short_outcome for row in anchors if row.short_outcome is not None]
    total = sum(row.effective_sample_weight for row in rows)
    return SessionWeightAudit(
        metrics.session_id,
        metrics.anchor_count,
        100 * metrics.anchor_count / len(rows),
        metrics.duration_seconds,
        metrics.median_anchor_spacing_seconds,
        metrics.occupied_temporal_bucket_count,
        metrics.temporal_span_bucket_count,
        metrics.temporal_coverage_ratio,
        metrics.coverage_state,
        len(long_outcomes),
        len(short_outcomes),
        sum(outcome is LabelOutcome.TP for outcome in long_outcomes),
        sum(outcome is LabelOutcome.SL for outcome in long_outcomes),
        sum(outcome is LabelOutcome.TP for outcome in short_outcomes),
        sum(outcome is LabelOutcome.SL for outcome in short_outcomes),
        session_weight,
        sum(weights),
        100 * sum(weights) / total,
        min(weights),
        sum(weights) / len(weights),
        max(weights),
    )


def _median_spacing(timestamps: list[datetime]) -> float | None:
    return _percentile(
        [
            (current - previous).total_seconds()
            for previous, current in zip(timestamps, timestamps[1:])
        ],
        50,
    )


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
