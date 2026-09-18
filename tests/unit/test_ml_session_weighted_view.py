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
    SessionCoverageState,
    build_anchored_training_view,
    build_session_weighted_training_view,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _session_evidence(
    session: str,
    start: datetime,
    count: int,
    *,
    offsets_seconds: list[int] | None = None,
    flip_outcomes: bool = False,
) -> tuple[list[FeatureSnapshot], list[OpportunityLabel]]:
    snapshots: list[FeatureSnapshot] = []
    labels: list[OpportunityLabel] = []
    offsets = offsets_seconds or [10 * index for index in range(count)]
    for index, offset in enumerate(offsets):
        timestamp = start + timedelta(seconds=offset)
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
        outcome = LabelOutcome.TP if (index % 2 == 0) ^ flip_outcomes else LabelOutcome.SL
        for side in (LabelSide.LONG, LabelSide.SHORT):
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
                    session,
                )
            )
    return snapshots, labels


def _m1a_view(*, flip_outcomes: bool = False):
    evidence = [
        _session_evidence("substantive-a", START, 120, flip_outcomes=flip_outcomes),
        _session_evidence(
            "substantive-b", START + timedelta(days=1), 120, flip_outcomes=flip_outcomes
        ),
        _session_evidence("sparse", START + timedelta(days=2), 1, flip_outcomes=flip_outcomes),
    ]
    return build_anchored_training_view(
        [snapshot for snapshots, _ in evidence for snapshot in snapshots],
        [label for _, labels in evidence for label in labels],
        origin_by_session={"substantive-a": "REAL", "substantive-b": "REAL", "sparse": "REAL"},
        config=AnchorConfig(
            minimum_interval_seconds=1.0,
            directional_state_change_threshold=1.0,
            confidence_context_state_change_threshold=1.0,
        ),
    )


def test_weights_are_deterministic_balanced_and_traceable() -> None:
    anchors = _m1a_view()
    first = build_session_weighted_training_view(anchors)
    second = build_session_weighted_training_view(anchors)
    audits = {audit.session_id: audit for audit in first.session_audits}

    assert first.to_json() == second.to_json()
    assert len(first.rows) == len(anchors.rows) == 241
    assert first.total_effective_weight == pytest.approx(241.0)
    assert first.weight_mean == pytest.approx(1.0)
    assert audits["substantive-a"].coverage_state is SessionCoverageState.SUBSTANTIVE
    assert audits["substantive-b"].coverage_state is SessionCoverageState.SUBSTANTIVE
    assert audits["sparse"].coverage_state is SessionCoverageState.SPARSE
    assert audits["substantive-a"].total_effective_weight == pytest.approx(
        audits["substantive-b"].total_effective_weight
    )
    assert audits["sparse"].total_effective_weight == pytest.approx(10.0)
    assert audits["sparse"].max_anchor_weight == pytest.approx(10.0)
    assert first.rows[0].anchor == anchors.rows[0]
    assert len(first.rows_for_directional_side(LabelSide.LONG)) == 241
    assert len(first.rows_for_confidence()) == 241


def test_weights_do_not_depend_on_finalized_outcomes() -> None:
    normal = build_session_weighted_training_view(_m1a_view())
    flipped = build_session_weighted_training_view(_m1a_view(flip_outcomes=True))

    assert [row.session_coverage_state for row in normal.rows] == [
        row.session_coverage_state for row in flipped.rows
    ]
    assert [row.session_weight for row in normal.rows] == [
        row.session_weight for row in flipped.rows
    ]
    assert [row.effective_sample_weight for row in normal.rows] == [
        row.effective_sample_weight for row in flipped.rows
    ]


def test_temporal_coverage_is_required_for_substantive_classification() -> None:
    offsets = [*range(50), *range(1800, 1850), *range(3600, 3620)]
    snapshots, labels = _session_evidence(
        "temporally-thin", START, len(offsets), offsets_seconds=offsets
    )
    anchors = build_anchored_training_view(
        snapshots,
        labels,
        origin_by_session={"temporally-thin": "REAL"},
        config=AnchorConfig(
            minimum_interval_seconds=0.5,
            directional_state_change_threshold=1.0,
            confidence_context_state_change_threshold=1.0,
        ),
    )

    audit = build_session_weighted_training_view(anchors).session_audits[0]

    assert audit.anchor_count == 120
    assert audit.effective_session_duration_seconds >= 900
    assert audit.temporal_coverage_ratio < 0.50
    assert audit.coverage_state is SessionCoverageState.SPARSE
