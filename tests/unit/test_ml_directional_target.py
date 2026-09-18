from datetime import datetime, timedelta, timezone

import pytest

from sn1per.domain import (
    V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
    V1_DIRECTIONAL_FEATURE_NAMES,
    FeatureSnapshot,
)
from sn1per.features import V1_FEATURE_SCHEMA_VERSION
from sn1per.labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from sn1per.ml import (
    AnchorConfig,
    DirectionalTargetReason,
    DirectionalTargetState,
    build_anchored_training_view,
    build_directional_target_view,
    build_m1d_dataset,
    build_session_weighted_training_view,
    derive_directional_target,
    directional_target_mapping_table,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("long_outcome", "short_outcome", "state", "reason"),
    [
        (
            LabelOutcome.TP,
            LabelOutcome.SL,
            DirectionalTargetState.LONG_ADVANTAGE,
            DirectionalTargetReason.LONG_TP_SHORT_SL,
        ),
        (
            LabelOutcome.SL,
            LabelOutcome.TP,
            DirectionalTargetState.SHORT_ADVANTAGE,
            DirectionalTargetReason.LONG_SL_SHORT_TP,
        ),
        (
            LabelOutcome.TP,
            LabelOutcome.TP,
            DirectionalTargetState.NO_CLEAR_EDGE,
            DirectionalTargetReason.BOTH_TP_CONFLICT,
        ),
        (
            LabelOutcome.SL,
            LabelOutcome.SL,
            DirectionalTargetState.NO_CLEAR_EDGE,
            DirectionalTargetReason.BOTH_SL_NO_EDGE,
        ),
        (
            LabelOutcome.TP,
            None,
            DirectionalTargetState.UNRESOLVED,
            DirectionalTargetReason.SHORT_OUTCOME_UNRESOLVED,
        ),
        (
            LabelOutcome.AMBIGUOUS,
            LabelOutcome.SL,
            DirectionalTargetState.UNRESOLVED,
            DirectionalTargetReason.LONG_OUTCOME_UNRESOLVED,
        ),
    ],
)
def test_directional_target_mapping_never_forces_conflicting_or_missing_evidence(
    long_outcome: LabelOutcome | None,
    short_outcome: LabelOutcome | None,
    state: DirectionalTargetState,
    reason: DirectionalTargetReason,
) -> None:
    assert derive_directional_target(long_outcome, short_outcome) == (state, reason)


def _weighted_view(outcomes: list[tuple[LabelOutcome | None, LabelOutcome | None]]):
    snapshots = []
    labels = []
    for index, (long_outcome, short_outcome) in enumerate(outcomes):
        timestamp = START + timedelta(seconds=10 * index)
        snapshots.append(
            FeatureSnapshot(
                timestamp,
                V1_FEATURE_SCHEMA_VERSION,
                {
                    **{name: 0.0 for name in V1_DIRECTIONAL_FEATURE_NAMES},
                    **{name: 0.0 for name in V1_CONFIDENCE_CONTEXT_FEATURE_NAMES},
                },
            )
        )
        for side, outcome in ((LabelSide.LONG, long_outcome), (LabelSide.SHORT, short_outcome)):
            if outcome is None:
                continue
            labels.append(
                OpportunityLabel(
                    "labels-v0",
                    timestamp,
                    side,
                    100.0,
                    150.0,
                    75.0,
                    outcome,
                    timestamp + timedelta(minutes=1),
                    60.0,
                    index,
                    "WING27",
                    "real-session",
                )
            )
    anchors = build_anchored_training_view(
        snapshots,
        labels,
        origin_by_session={"real-session": "REAL"},
        config=AnchorConfig(
            minimum_interval_seconds=1.0,
            directional_state_change_threshold=1.0,
            confidence_context_state_change_threshold=1.0,
        ),
    )
    return build_session_weighted_training_view(anchors)


def test_target_view_preserves_m1b_weights_and_excludes_unresolved_from_training() -> None:
    weighted = _weighted_view(
        [
            (LabelOutcome.TP, LabelOutcome.SL),
            (LabelOutcome.SL, LabelOutcome.TP),
            (LabelOutcome.TP, LabelOutcome.TP),
            (LabelOutcome.SL, LabelOutcome.SL),
            (LabelOutcome.TP, None),
        ]
    )
    first = build_directional_target_view(weighted)
    second = build_directional_target_view(weighted)

    assert first.to_json() == second.to_json()
    assert [row.target_state for row in first.rows] == [
        DirectionalTargetState.LONG_ADVANTAGE,
        DirectionalTargetState.SHORT_ADVANTAGE,
        DirectionalTargetState.NO_CLEAR_EDGE,
        DirectionalTargetState.NO_CLEAR_EDGE,
        DirectionalTargetState.UNRESOLVED,
    ]
    assert [row.effective_sample_weight for row in first.rows] == [
        row.effective_sample_weight for row in weighted.rows
    ]
    assert [row.source for row in first.rows] == [row.source for row in weighted.rows]
    assert first.rows[0].weighted_anchor == weighted.rows[0]
    assert [row.binary_target for row in first.supervised_projection(LabelSide.LONG)] == [
        1,
        0,
        0,
        0,
    ]
    assert [row.binary_target for row in first.supervised_projection(LabelSide.SHORT)] == [
        0,
        1,
        0,
        0,
    ]
    assert all(
        row.target.target_state is not DirectionalTargetState.UNRESOLVED
        for row in first.supervised_projection(LabelSide.LONG)
    )
    assert len(first.conflict_audits) == 25
    assert len(directional_target_mapping_table()) == 25


def test_m1d_dataset_uses_only_resolved_directional_views_and_preserves_weights() -> None:
    weighted = _weighted_view(
        [
            (LabelOutcome.TP, LabelOutcome.SL),
            (LabelOutcome.SL, LabelOutcome.TP),
            (LabelOutcome.TP, LabelOutcome.TP),
            (LabelOutcome.SL, LabelOutcome.SL),
            (LabelOutcome.TP, None),
        ]
    )
    targets = build_directional_target_view(weighted)
    dataset = build_m1d_dataset(targets)

    assert dataset.sample_count == 4
    assert dataset.features.shape == (4, len(V1_DIRECTIONAL_FEATURE_NAMES))
    assert dataset.long_targets.tolist() == [1, 0, 0, 0]
    assert dataset.short_targets.tolist() == [0, 1, 0, 0]
    assert dataset.weights.tolist() == [row.effective_sample_weight for row in weighted.rows[:4]]
