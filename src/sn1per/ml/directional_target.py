"""Deterministic M1C directional targets derived from M1B weighted anchors."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

from ..labels.contracts import LabelOutcome, LabelSide
from .session_weighted_view import (
    WEIGHTED_VIEW_SCHEMA_VERSION,
    SessionWeightedTrainingView,
    WeightedTrainingAnchor,
)

DIRECTIONAL_TARGET_SCHEMA_VERSION = "iv2-directional-target-v1"


class DirectionalTargetError(ValueError):
    """Raised when M1B anchors cannot form a deterministic directional target view."""


class DirectionalTargetState(StrEnum):
    LONG_ADVANTAGE = "LONG_ADVANTAGE"
    SHORT_ADVANTAGE = "SHORT_ADVANTAGE"
    NO_CLEAR_EDGE = "NO_CLEAR_EDGE"
    UNRESOLVED = "UNRESOLVED"


class DirectionalTargetReason(StrEnum):
    LONG_TP_SHORT_SL = "LONG_TP_SHORT_SL"
    LONG_SL_SHORT_TP = "LONG_SL_SHORT_TP"
    BOTH_TP_CONFLICT = "BOTH_TP_CONFLICT"
    BOTH_SL_NO_EDGE = "BOTH_SL_NO_EDGE"
    LONG_OUTCOME_UNRESOLVED = "LONG_OUTCOME_UNRESOLVED"
    SHORT_OUTCOME_UNRESOLVED = "SHORT_OUTCOME_UNRESOLVED"
    BOTH_OUTCOMES_UNRESOLVED = "BOTH_OUTCOMES_UNRESOLVED"


@dataclass(frozen=True, slots=True)
class DirectionalTargetMapping:
    """One explicit outcome-combination rule, including censored evidence."""

    long_outcome_evidence: str
    short_outcome_evidence: str
    target_state: DirectionalTargetState
    target_reason: DirectionalTargetReason

    def to_dict(self) -> dict[str, object]:
        return {
            "long_outcome_evidence": self.long_outcome_evidence,
            "short_outcome_evidence": self.short_outcome_evidence,
            "target_state": self.target_state.value,
            "target_reason": self.target_reason.value,
        }


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class DirectionalTarget:
    """One fully traceable directional state over an existing weighted M1B anchor."""

    weighted_anchor: WeightedTrainingAnchor
    target_state: DirectionalTargetState
    target_reason: DirectionalTargetReason

    @property
    def source(self):
        return self.weighted_anchor.source

    @property
    def long_outcome(self) -> LabelOutcome | None:
        return self.weighted_anchor.anchor.long_outcome

    @property
    def short_outcome(self) -> LabelOutcome | None:
        return self.weighted_anchor.anchor.short_outcome

    @property
    def effective_sample_weight(self) -> float:
        return self.weighted_anchor.effective_sample_weight

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source.to_dict(),
            "session_id": self.source.session_id,
            "timestamp_utc": self.source.timestamp_utc.isoformat(),
            "target_state": self.target_state.value,
            "target_reason": self.target_reason.value,
            "long_outcome": self.long_outcome.value if self.long_outcome else None,
            "short_outcome": self.short_outcome.value if self.short_outcome else None,
            "effective_sample_weight": self.effective_sample_weight,
            "weighted_anchor": self.weighted_anchor.to_dict(),
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


@dataclass(frozen=True, slots=True)
class DirectionalTargetDistribution:
    target_state: DirectionalTargetState
    count: int
    share_pct: float
    effective_weighted_mass: float

    def to_dict(self) -> dict[str, object]:
        return {
            "target_state": self.target_state.value,
            "count": self.count,
            "share_pct": self.share_pct,
            "effective_weighted_mass": self.effective_weighted_mass,
        }


@dataclass(frozen=True, slots=True)
class DirectionalSessionTargetAudit:
    session_id: str
    anchor_count: int
    distributions: tuple[DirectionalTargetDistribution, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "anchor_count": self.anchor_count,
            "distributions": [item.to_dict() for item in self.distributions],
        }


@dataclass(frozen=True, slots=True)
class DirectionalConflictAudit:
    long_outcome_evidence: str
    short_outcome_evidence: str
    target_state: DirectionalTargetState
    target_reason: DirectionalTargetReason
    count: int
    effective_weighted_mass: float

    def to_dict(self) -> dict[str, object]:
        return {
            "long_outcome_evidence": self.long_outcome_evidence,
            "short_outcome_evidence": self.short_outcome_evidence,
            "target_state": self.target_state.value,
            "target_reason": self.target_reason.value,
            "count": self.count,
            "effective_weighted_mass": self.effective_weighted_mass,
        }


@dataclass(frozen=True, slots=True)
class DirectionalSupervisedExample:
    """Future trainer projection; unresolved evidence is intentionally absent."""

    target: DirectionalTarget
    model_side: LabelSide
    binary_target: int
    effective_sample_weight: float

    def __post_init__(self) -> None:
        if self.target.target_state is DirectionalTargetState.UNRESOLVED:
            raise DirectionalTargetError("UNRESOLVED targets cannot enter supervised projection")
        if self.binary_target not in (0, 1):
            raise DirectionalTargetError("binary_target must be 0 or 1")
        if self.effective_sample_weight != self.target.effective_sample_weight:
            raise DirectionalTargetError("supervised projection must preserve M1B sample weight")


@dataclass(frozen=True, slots=True)
class DirectionalTargetView:
    schema_version: str
    weighted_view_schema_version: str
    rows: tuple[DirectionalTarget, ...]
    global_distribution: tuple[DirectionalTargetDistribution, ...]
    session_audits: tuple[DirectionalSessionTargetAudit, ...]
    conflict_audits: tuple[DirectionalConflictAudit, ...]

    def supervised_projection(self, side: LabelSide) -> tuple[DirectionalSupervisedExample, ...]:
        """Project one binary target per resolved anchor for a future directional trainer."""
        positive = (
            DirectionalTargetState.LONG_ADVANTAGE
            if side is LabelSide.LONG
            else DirectionalTargetState.SHORT_ADVANTAGE
        )
        return tuple(
            DirectionalSupervisedExample(
                target,
                side,
                int(target.target_state is positive),
                target.effective_sample_weight,
            )
            for target in self.rows
            if target.target_state is not DirectionalTargetState.UNRESOLVED
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "weighted_view_schema_version": self.weighted_view_schema_version,
            "global_distribution": [item.to_dict() for item in self.global_distribution],
            "session_audits": [item.to_dict() for item in self.session_audits],
            "conflict_audits": [item.to_dict() for item in self.conflict_audits],
            "mapping_table": [item.to_dict() for item in directional_target_mapping_table()],
            "rows": [row.to_dict() for row in self.rows],
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


def build_directional_target_view(
    weighted_view: SessionWeightedTrainingView,
) -> DirectionalTargetView:
    """Derive targets solely from M1B-carried finalized TP/SL outcome evidence."""
    if weighted_view.schema_version != WEIGHTED_VIEW_SCHEMA_VERSION:
        raise DirectionalTargetError("directional target derivation requires an M1B weighted view")
    rows = tuple(_target_from_anchor(anchor) for anchor in weighted_view.rows)
    return DirectionalTargetView(
        DIRECTIONAL_TARGET_SCHEMA_VERSION,
        weighted_view.schema_version,
        rows,
        _distribution(rows),
        _session_audits(rows),
        _conflict_audits(rows),
    )


def derive_directional_target(
    long_outcome: LabelOutcome | None, short_outcome: LabelOutcome | None
) -> tuple[DirectionalTargetState, DirectionalTargetReason]:
    """Map two causal outcomes to exactly one directional state without forcing conflict."""
    if long_outcome is LabelOutcome.TP and short_outcome is LabelOutcome.SL:
        return DirectionalTargetState.LONG_ADVANTAGE, DirectionalTargetReason.LONG_TP_SHORT_SL
    if long_outcome is LabelOutcome.SL and short_outcome is LabelOutcome.TP:
        return DirectionalTargetState.SHORT_ADVANTAGE, DirectionalTargetReason.LONG_SL_SHORT_TP
    if long_outcome is LabelOutcome.TP and short_outcome is LabelOutcome.TP:
        return DirectionalTargetState.NO_CLEAR_EDGE, DirectionalTargetReason.BOTH_TP_CONFLICT
    if long_outcome is LabelOutcome.SL and short_outcome is LabelOutcome.SL:
        return DirectionalTargetState.NO_CLEAR_EDGE, DirectionalTargetReason.BOTH_SL_NO_EDGE
    if not _is_final(long_outcome) and not _is_final(short_outcome):
        return (
            DirectionalTargetState.UNRESOLVED,
            DirectionalTargetReason.BOTH_OUTCOMES_UNRESOLVED,
        )
    if not _is_final(long_outcome):
        return DirectionalTargetState.UNRESOLVED, DirectionalTargetReason.LONG_OUTCOME_UNRESOLVED
    return DirectionalTargetState.UNRESOLVED, DirectionalTargetReason.SHORT_OUTCOME_UNRESOLVED


def directional_target_mapping_table() -> tuple[DirectionalTargetMapping, ...]:
    """Return the complete deterministic TP/SL/censored mapping used by M1C."""
    outcomes: tuple[LabelOutcome | None, ...] = (
        LabelOutcome.TP,
        LabelOutcome.SL,
        LabelOutcome.UNRESOLVED,
        LabelOutcome.AMBIGUOUS,
        None,
    )
    return tuple(
        DirectionalTargetMapping(
            _evidence(long_outcome),
            _evidence(short_outcome),
            *derive_directional_target(long_outcome, short_outcome),
        )
        for long_outcome in outcomes
        for short_outcome in outcomes
    )


def _target_from_anchor(anchor: WeightedTrainingAnchor) -> DirectionalTarget:
    state, reason = derive_directional_target(
        anchor.anchor.long_outcome, anchor.anchor.short_outcome
    )
    return DirectionalTarget(anchor, state, reason)


def _distribution(rows: tuple[DirectionalTarget, ...]) -> tuple[DirectionalTargetDistribution, ...]:
    return _state_distribution(rows)


def _session_audits(
    rows: tuple[DirectionalTarget, ...],
) -> tuple[DirectionalSessionTargetAudit, ...]:
    by_session: dict[str, list[DirectionalTarget]] = defaultdict(list)
    for row in rows:
        by_session[row.source.session_id].append(row)
    return tuple(
        DirectionalSessionTargetAudit(session_id, len(items), _state_distribution(tuple(items)))
        for session_id, items in sorted(by_session.items())
    )


def _state_distribution(
    rows: tuple[DirectionalTarget, ...],
) -> tuple[DirectionalTargetDistribution, ...]:
    total = len(rows)
    return tuple(
        DirectionalTargetDistribution(
            state,
            sum(row.target_state is state for row in rows),
            100 * sum(row.target_state is state for row in rows) / total if total else 0.0,
            sum(row.effective_sample_weight for row in rows if row.target_state is state),
        )
        for state in DirectionalTargetState
    )


def _conflict_audits(rows: tuple[DirectionalTarget, ...]) -> tuple[DirectionalConflictAudit, ...]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(_evidence(row.long_outcome), _evidence(row.short_outcome))].append(
            row.effective_sample_weight
        )
    return tuple(
        DirectionalConflictAudit(
            mapping.long_outcome_evidence,
            mapping.short_outcome_evidence,
            mapping.target_state,
            mapping.target_reason,
            len(grouped[(mapping.long_outcome_evidence, mapping.short_outcome_evidence)]),
            sum(grouped[(mapping.long_outcome_evidence, mapping.short_outcome_evidence)]),
        )
        for mapping in directional_target_mapping_table()
    )


def _is_final(outcome: LabelOutcome | None) -> bool:
    return outcome in (LabelOutcome.TP, LabelOutcome.SL)


def _evidence(outcome: LabelOutcome | None) -> str:
    return outcome.value if outcome is not None else "MISSING"
