"""Deterministic, causal sampling view for Intelligence V2 training evidence.

This module deliberately creates an in-memory derived view.  It never rewrites
the append-only experience records and it does not train or load a model.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Mapping

from ..domain import (
    V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
    V1_DIRECTIONAL_FEATURE_NAMES,
    ConfidenceContextFeatureSet,
    DirectionalFeatureSet,
    FeatureSnapshot,
    feature_views_from_snapshot,
)
from ..features.schema import V1_FEATURE_SCHEMA_VERSION
from ..labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from .confidence import ConfidenceDatasetError, read_real_v1_experience

ANCHOR_VIEW_SCHEMA_VERSION = "iv2-anchored-training-view-v1"


class AnchorViewError(ValueError):
    """Raised when evidence cannot safely form an anchored training view."""


class AnchorReason(StrEnum):
    INITIAL = "INITIAL"
    MINIMUM_INTERVAL = "MINIMUM_INTERVAL"
    DIRECTIONAL_STATE_CHANGE = "DIRECTIONAL_STATE_CHANGE"
    CONFIDENCE_CONTEXT_STATE_CHANGE = "CONFIDENCE_CONTEXT_STATE_CHANGE"
    FINALIZED_OUTCOME_STATE_CHANGE = "FINALIZED_OUTCOME_STATE_CHANGE"


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        raise AnchorViewError("timestamps must be timezone-aware")
    return timestamp.astimezone(timezone.utc)


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class AnchorConfig:
    """Fixed, causal thresholds for thinning adjacent correlated snapshots.

    State distance is the mean capped absolute feature delta.  Capping every
    feature at one unit prevents a single high-scale activity feature from
    dominating a family transition.  The thresholds are deliberately fixed in
    config rather than learned from the current or a future session.
    """

    minimum_interval_seconds: float = 5.0
    directional_state_change_threshold: float = 0.40
    confidence_context_state_change_threshold: float = 0.30
    feature_delta_cap: float = 1.0
    causal_only: bool = True
    include_finalized_outcome_state_change: bool = False

    def __post_init__(self) -> None:
        if self.minimum_interval_seconds <= 0:
            raise AnchorViewError("minimum_interval_seconds must be positive")
        if not 0 < self.directional_state_change_threshold <= 1:
            raise AnchorViewError("directional_state_change_threshold must be in (0, 1]")
        if not 0 < self.confidence_context_state_change_threshold <= 1:
            raise AnchorViewError("confidence_context_state_change_threshold must be in (0, 1]")
        if self.feature_delta_cap <= 0 or not math.isfinite(self.feature_delta_cap):
            raise AnchorViewError("feature_delta_cap must be finite and positive")
        if self.causal_only and self.include_finalized_outcome_state_change:
            raise AnchorViewError(
                "causal anchored views cannot select rows from finalized outcome changes"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "minimum_interval_seconds": self.minimum_interval_seconds,
            "directional_state_change_threshold": self.directional_state_change_threshold,
            "confidence_context_state_change_threshold": (
                self.confidence_context_state_change_threshold
            ),
            "feature_delta_cap": self.feature_delta_cap,
            "causal_only": self.causal_only,
            "include_finalized_outcome_state_change": self.include_finalized_outcome_state_change,
        }


@dataclass(frozen=True, slots=True)
class AnchorSourceIdentity:
    session_id: str
    timestamp_utc: datetime
    long_source_sequence: int | None
    short_source_sequence: int | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", _utc(self.timestamp_utc))
        if not self.session_id:
            raise AnchorViewError("source session_id must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "long_source_sequence": self.long_source_sequence,
            "short_source_sequence": self.short_source_sequence,
        }


@dataclass(frozen=True, slots=True)
class AnchoredTrainingRow:
    """One traceable anchor retaining both V2 family views and final labels."""

    source: AnchorSourceIdentity
    prediction_id: str
    directional_features: DirectionalFeatureSet
    confidence_context_features: ConfidenceContextFeatureSet
    long_outcome: LabelOutcome | None
    short_outcome: LabelOutcome | None
    anchor_reasons: tuple[AnchorReason, ...]
    directional_state_distance: float | None
    confidence_context_state_distance: float | None

    def __post_init__(self) -> None:
        if not self.prediction_id:
            raise AnchorViewError("prediction_id must not be empty")
        if self.directional_features.prediction_id != self.prediction_id:
            raise AnchorViewError("directional feature view identity does not match anchor")
        if self.confidence_context_features.prediction_id != self.prediction_id:
            raise AnchorViewError("confidence/context feature view identity does not match anchor")
        if not self.anchor_reasons:
            raise AnchorViewError("an anchored row requires at least one reason")
        object.__setattr__(
            self,
            "anchor_reasons",
            tuple(sorted(set(self.anchor_reasons), key=lambda reason: reason.value)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source.to_dict(),
            "prediction_id": self.prediction_id,
            "directional_features": self.directional_features.to_dict(),
            "confidence_context_features": self.confidence_context_features.to_dict(),
            "long_outcome": self.long_outcome.value if self.long_outcome else None,
            "short_outcome": self.short_outcome.value if self.short_outcome else None,
            "anchor_reasons": [reason.value for reason in self.anchor_reasons],
            "directional_state_distance": self.directional_state_distance,
            "confidence_context_state_distance": self.confidence_context_state_distance,
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


@dataclass(frozen=True, slots=True)
class SessionRedundancyAudit:
    session_id: str
    finalized_timestamp_rows: int
    finalized_long_rows: int
    finalized_short_rows: int
    median_adjacent_spacing_seconds: float | None
    p95_adjacent_spacing_seconds: float | None
    median_anchor_spacing_seconds: float | None
    p95_anchor_spacing_seconds: float | None
    repeated_long_label_rows: int
    repeated_short_label_rows: int
    repeated_long_label_run_count: int
    repeated_short_label_run_count: int
    maximum_long_label_run_length: int
    maximum_short_label_run_length: int
    near_identical_directional_pairs: int
    near_identical_confidence_context_pairs: int
    adjacent_pair_count: int
    rows_per_minute: float | None
    effective_state_transition_count: int
    anchor_count: int
    minimum_interval_anchor_count: int
    directional_state_transition_count: int
    confidence_context_state_transition_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "finalized_timestamp_rows": self.finalized_timestamp_rows,
            "finalized_long_rows": self.finalized_long_rows,
            "finalized_short_rows": self.finalized_short_rows,
            "median_adjacent_spacing_seconds": self.median_adjacent_spacing_seconds,
            "p95_adjacent_spacing_seconds": self.p95_adjacent_spacing_seconds,
            "median_anchor_spacing_seconds": self.median_anchor_spacing_seconds,
            "p95_anchor_spacing_seconds": self.p95_anchor_spacing_seconds,
            "repeated_long_label_rows": self.repeated_long_label_rows,
            "repeated_short_label_rows": self.repeated_short_label_rows,
            "repeated_long_label_run_count": self.repeated_long_label_run_count,
            "repeated_short_label_run_count": self.repeated_short_label_run_count,
            "maximum_long_label_run_length": self.maximum_long_label_run_length,
            "maximum_short_label_run_length": self.maximum_short_label_run_length,
            "near_identical_directional_pairs": self.near_identical_directional_pairs,
            "near_identical_confidence_context_pairs": self.near_identical_confidence_context_pairs,
            "adjacent_pair_count": self.adjacent_pair_count,
            "rows_per_minute": self.rows_per_minute,
            "effective_state_transition_count": self.effective_state_transition_count,
            "anchor_count": self.anchor_count,
            "minimum_interval_anchor_count": self.minimum_interval_anchor_count,
            "directional_state_transition_count": self.directional_state_transition_count,
            "confidence_context_state_transition_count": (
                self.confidence_context_state_transition_count
            ),
        }


@dataclass(frozen=True, slots=True)
class AnchoredTrainingView:
    schema_version: str
    config: AnchorConfig
    rows: tuple[AnchoredTrainingRow, ...]
    session_audits: tuple[SessionRedundancyAudit, ...]
    excluded_non_real_rows: int
    excluded_unfinalized_rows: int
    skipped_missing_snapshot_rows: int
    skipped_missing_feature_rows: int

    @property
    def raw_finalized_timestamp_rows(self) -> int:
        return sum(audit.finalized_timestamp_rows for audit in self.session_audits)

    @property
    def reduction_fraction(self) -> float:
        if not self.raw_finalized_timestamp_rows:
            return 0.0
        return 1 - (len(self.rows) / self.raw_finalized_timestamp_rows)

    @property
    def median_anchor_spacing_seconds(self) -> float | None:
        return _percentile(self._anchor_spacings_seconds(), 50)

    @property
    def p95_anchor_spacing_seconds(self) -> float | None:
        return _percentile(self._anchor_spacings_seconds(), 95)

    def _anchor_spacings_seconds(self) -> list[float]:
        by_session: dict[str, list[datetime]] = defaultdict(list)
        for row in self.rows:
            by_session[row.source.session_id].append(row.source.timestamp_utc)
        return [
            (current - previous).total_seconds()
            for timestamps in by_session.values()
            for previous, current in zip(sorted(timestamps), sorted(timestamps)[1:], strict=False)
        ]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "config": self.config.to_dict(),
            "raw_finalized_timestamp_rows": self.raw_finalized_timestamp_rows,
            "anchored_timestamp_rows": len(self.rows),
            "reduction_fraction": self.reduction_fraction,
            "median_anchor_spacing_seconds": self.median_anchor_spacing_seconds,
            "p95_anchor_spacing_seconds": self.p95_anchor_spacing_seconds,
            "excluded_non_real_rows": self.excluded_non_real_rows,
            "excluded_unfinalized_rows": self.excluded_unfinalized_rows,
            "skipped_missing_snapshot_rows": self.skipped_missing_snapshot_rows,
            "skipped_missing_feature_rows": self.skipped_missing_feature_rows,
            "session_audits": [audit.to_dict() for audit in self.session_audits],
            "rows": [row.to_dict() for row in self.rows],
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


def build_anchored_training_view(
    snapshots: Iterable[FeatureSnapshot],
    labels: Iterable[OpportunityLabel],
    *,
    origin_by_session: Mapping[str, str],
    config: AnchorConfig = AnchorConfig(),
) -> AnchoredTrainingView:
    """Build a chronological REAL-only anchored view without touching raw evidence."""
    if not origin_by_session:
        raise AnchorViewError("explicit session origins are required")
    snapshot_by_timestamp: dict[datetime, FeatureSnapshot] = {}
    for snapshot in snapshots:
        timestamp = _utc(snapshot.timestamp_utc)
        snapshot_by_timestamp.setdefault(timestamp, snapshot)

    grouped: dict[str, dict[datetime, dict[LabelSide, OpportunityLabel]]] = defaultdict(dict)
    excluded_non_real = 0
    excluded_unfinalized = 0
    for label in labels:
        session_id = label.session_id or ""
        if origin_by_session.get(session_id) != "REAL":
            excluded_non_real += 1
            continue
        if label.outcome not in (LabelOutcome.TP, LabelOutcome.SL):
            excluded_unfinalized += 1
            continue
        if not session_id:
            raise AnchorViewError("REAL labels require a session_id")
        timestamp = _utc(label.timestamp_utc)
        by_side = grouped[session_id].setdefault(timestamp, {})
        prior = by_side.get(label.side)
        if prior is None or _label_order(label) < _label_order(prior):
            by_side[label.side] = label

    rows: list[AnchoredTrainingRow] = []
    audits: list[SessionRedundancyAudit] = []
    missing_snapshots = 0
    missing_features = 0
    for session_id in sorted(grouped):
        candidates: list[_CandidateRow] = []
        for timestamp, labels_by_side in sorted(grouped[session_id].items()):
            snapshot = snapshot_by_timestamp.get(timestamp)
            if snapshot is None:
                missing_snapshots += len(labels_by_side)
                continue
            if snapshot.feature_schema_version != V1_FEATURE_SCHEMA_VERSION:
                raise AnchorViewError("anchored view requires features-v1 snapshots")
            if not _has_all_v2_features(snapshot):
                missing_features += len(labels_by_side)
                continue
            candidates.append(_candidate_row(session_id, timestamp, snapshot, labels_by_side))

        anchored, audit = _anchor_session(candidates, config)
        rows.extend(anchored)
        audits.append(audit)
    return AnchoredTrainingView(
        ANCHOR_VIEW_SCHEMA_VERSION,
        config,
        tuple(rows),
        tuple(audits),
        excluded_non_real,
        excluded_unfinalized,
        missing_snapshots,
        missing_features,
    )


def build_real_anchored_training_view_from_experience(
    root: str | Path = "data", *, config: AnchorConfig = AnchorConfig()
) -> AnchoredTrainingView:
    """Load compatible REAL V1 evidence and materialize only the derived view."""
    try:
        snapshots, labels, sessions = read_real_v1_experience(root)
    except ConfidenceDatasetError as exc:
        raise AnchorViewError(str(exc)) from exc
    return build_anchored_training_view(
        snapshots,
        labels,
        origin_by_session={session: "REAL" for session in sorted(sessions)},
        config=config,
    )


@dataclass(frozen=True, slots=True)
class _CandidateRow:
    source: AnchorSourceIdentity
    prediction_id: str
    directional_features: DirectionalFeatureSet
    confidence_context_features: ConfidenceContextFeatureSet
    long_outcome: LabelOutcome | None
    short_outcome: LabelOutcome | None


def _candidate_row(
    session_id: str,
    timestamp: datetime,
    snapshot: FeatureSnapshot,
    labels_by_side: Mapping[LabelSide, OpportunityLabel],
) -> _CandidateRow:
    long_label = labels_by_side.get(LabelSide.LONG)
    short_label = labels_by_side.get(LabelSide.SHORT)
    source = AnchorSourceIdentity(
        session_id,
        timestamp,
        long_label.source_sequence if long_label else None,
        short_label.source_sequence if short_label else None,
    )
    identity = (
        "iv2-anchor-" + hashlib.sha256(_json(source.to_dict()).encode("utf-8")).hexdigest()[:24]
    )
    directional, confidence_context = feature_views_from_snapshot(snapshot, identity)
    return _CandidateRow(
        source,
        identity,
        directional,
        confidence_context,
        long_label.outcome if long_label else None,
        short_label.outcome if short_label else None,
    )


def _anchor_session(
    candidates: list[_CandidateRow], config: AnchorConfig
) -> tuple[list[AnchoredTrainingRow], SessionRedundancyAudit]:
    if not candidates:
        raise AnchorViewError("a REAL session has no compatible finalized V1 rows")
    anchored: list[AnchoredTrainingRow] = []
    directional_distances: list[float] = []
    confidence_distances: list[float] = []
    gaps: list[float] = []
    for prior, current in zip(candidates, candidates[1:], strict=False):
        gaps.append((current.source.timestamp_utc - prior.source.timestamp_utc).total_seconds())
        directional_distances.append(
            _state_distance(
                prior.directional_features.features,
                current.directional_features.features,
                config.feature_delta_cap,
            )
        )
        confidence_distances.append(
            _state_distance(
                prior.confidence_context_features.features,
                current.confidence_context_features.features,
                config.feature_delta_cap,
            )
        )

    last_anchor: _CandidateRow | None = None
    for candidate in candidates:
        reasons: set[AnchorReason] = set()
        directional_distance: float | None = None
        confidence_distance: float | None = None
        if last_anchor is None:
            reasons.add(AnchorReason.INITIAL)
        else:
            elapsed = (
                candidate.source.timestamp_utc - last_anchor.source.timestamp_utc
            ).total_seconds()
            directional_distance = _state_distance(
                last_anchor.directional_features.features,
                candidate.directional_features.features,
                config.feature_delta_cap,
            )
            confidence_distance = _state_distance(
                last_anchor.confidence_context_features.features,
                candidate.confidence_context_features.features,
                config.feature_delta_cap,
            )
            if elapsed >= config.minimum_interval_seconds:
                reasons.add(AnchorReason.MINIMUM_INTERVAL)
            if directional_distance >= config.directional_state_change_threshold:
                reasons.add(AnchorReason.DIRECTIONAL_STATE_CHANGE)
            if confidence_distance >= config.confidence_context_state_change_threshold:
                reasons.add(AnchorReason.CONFIDENCE_CONTEXT_STATE_CHANGE)
            if config.include_finalized_outcome_state_change and _outcome_state(
                candidate
            ) != _outcome_state(last_anchor):
                reasons.add(AnchorReason.FINALIZED_OUTCOME_STATE_CHANGE)
        if reasons:
            anchored.append(
                AnchoredTrainingRow(
                    candidate.source,
                    candidate.prediction_id,
                    candidate.directional_features,
                    candidate.confidence_context_features,
                    candidate.long_outcome,
                    candidate.short_outcome,
                    tuple(reasons),
                    directional_distance,
                    confidence_distance,
                )
            )
            last_anchor = candidate

    elapsed_minutes = (
        (candidates[-1].source.timestamp_utc - candidates[0].source.timestamp_utc).total_seconds()
        / 60
        if len(candidates) > 1
        else None
    )
    repeated_long, long_runs, max_long_run = _repeated_label_runs(
        [candidate.long_outcome for candidate in candidates]
    )
    repeated_short, short_runs, max_short_run = _repeated_label_runs(
        [candidate.short_outcome for candidate in candidates]
    )
    directional_transitions = sum(
        AnchorReason.DIRECTIONAL_STATE_CHANGE in row.anchor_reasons for row in anchored
    )
    confidence_transitions = sum(
        AnchorReason.CONFIDENCE_CONTEXT_STATE_CHANGE in row.anchor_reasons for row in anchored
    )
    anchor_gaps = [
        (current.source.timestamp_utc - previous.source.timestamp_utc).total_seconds()
        for previous, current in zip(anchored, anchored[1:], strict=False)
    ]
    audit = SessionRedundancyAudit(
        session_id=candidates[0].source.session_id,
        finalized_timestamp_rows=len(candidates),
        finalized_long_rows=sum(item.long_outcome is not None for item in candidates),
        finalized_short_rows=sum(item.short_outcome is not None for item in candidates),
        median_adjacent_spacing_seconds=_percentile(gaps, 50),
        p95_adjacent_spacing_seconds=_percentile(gaps, 95),
        median_anchor_spacing_seconds=_percentile(anchor_gaps, 50),
        p95_anchor_spacing_seconds=_percentile(anchor_gaps, 95),
        repeated_long_label_rows=repeated_long,
        repeated_short_label_rows=repeated_short,
        repeated_long_label_run_count=long_runs,
        repeated_short_label_run_count=short_runs,
        maximum_long_label_run_length=max_long_run,
        maximum_short_label_run_length=max_short_run,
        near_identical_directional_pairs=sum(
            distance < config.directional_state_change_threshold
            for distance in directional_distances
        ),
        near_identical_confidence_context_pairs=sum(
            distance < config.confidence_context_state_change_threshold
            for distance in confidence_distances
        ),
        adjacent_pair_count=len(gaps),
        rows_per_minute=(
            len(candidates) / elapsed_minutes if elapsed_minutes and elapsed_minutes > 0 else None
        ),
        effective_state_transition_count=sum(
            AnchorReason.DIRECTIONAL_STATE_CHANGE in row.anchor_reasons
            or AnchorReason.CONFIDENCE_CONTEXT_STATE_CHANGE in row.anchor_reasons
            for row in anchored
        ),
        anchor_count=len(anchored),
        minimum_interval_anchor_count=sum(
            AnchorReason.MINIMUM_INTERVAL in row.anchor_reasons for row in anchored
        ),
        directional_state_transition_count=directional_transitions,
        confidence_context_state_transition_count=confidence_transitions,
    )
    return anchored, audit


def _state_distance(
    before: Mapping[str, float], after: Mapping[str, float], delta_cap: float
) -> float:
    if tuple(before) != tuple(after):
        raise AnchorViewError("feature-family state comparison requires identical feature names")
    return sum(
        min(abs(after[name] - before[name]), delta_cap) / delta_cap for name in before
    ) / len(before)


def _outcome_state(candidate: _CandidateRow) -> tuple[LabelOutcome | None, LabelOutcome | None]:
    return candidate.long_outcome, candidate.short_outcome


def _has_all_v2_features(snapshot: FeatureSnapshot) -> bool:
    return all(
        name in snapshot.numeric_features and math.isfinite(float(snapshot.numeric_features[name]))
        for name in (*V1_DIRECTIONAL_FEATURE_NAMES, *V1_CONFIDENCE_CONTEXT_FEATURE_NAMES)
    )


def _label_order(label: OpportunityLabel) -> tuple[bool, int]:
    return (
        label.source_sequence is None,
        label.source_sequence if label.source_sequence is not None else -1,
    )


def _repeated_label_runs(
    outcomes: list[LabelOutcome | None],
) -> tuple[int, int, int]:
    """Return repeated rows, repeated runs, and longest run without crossing gaps."""
    repeated_rows = 0
    repeated_runs = 0
    maximum_length = 0
    prior: LabelOutcome | None = None
    length = 0
    for outcome in outcomes:
        if outcome is None:
            prior = None
            length = 0
            continue
        if outcome == prior:
            length += 1
            repeated_rows += 1
            if length == 2:
                repeated_runs += 1
        else:
            prior = outcome
            length = 1
        maximum_length = max(maximum_length, length)
    return repeated_rows, repeated_runs, maximum_length


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)
