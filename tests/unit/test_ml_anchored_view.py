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
    AnchorReason,
    AnchorViewError,
    build_anchored_training_view,
    build_datasets,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _snapshot(
    timestamp: datetime, directional: float = 0.0, confidence: float = 0.0
) -> FeatureSnapshot:
    return FeatureSnapshot(
        timestamp,
        V1_FEATURE_SCHEMA_VERSION,
        {
            **{name: directional for name in V1_DIRECTIONAL_FEATURE_NAMES},
            **{name: confidence for name in V1_CONFIDENCE_CONTEXT_FEATURE_NAMES},
        },
    )


def _label(
    timestamp: datetime,
    side: LabelSide,
    outcome: LabelOutcome,
    sequence: int,
    session: str = "real-session",
) -> OpportunityLabel:
    return OpportunityLabel(
        "labels-v0",
        timestamp,
        side,
        100.0,
        150.0,
        75.0,
        outcome,
        timestamp + timedelta(minutes=1),
        60.0,
        sequence,
        "WING27",
        session,
    )


def _evidence(rows: list[tuple[datetime, float, float]], session: str = "real-session"):
    snapshots = [
        _snapshot(timestamp, directional, confidence) for timestamp, directional, confidence in rows
    ]
    labels = [
        _label(timestamp, side, LabelOutcome.TP if index % 2 else LabelOutcome.SL, index, session)
        for index, (timestamp, _, _) in enumerate(rows)
        for side in (LabelSide.LONG, LabelSide.SHORT)
    ]
    return snapshots, labels


def test_anchored_view_is_deterministic_and_retains_v2_traceability() -> None:
    rows = [
        (START, 0.0, 0.0),
        (START + timedelta(seconds=1), 0.0, 0.0),
        (START + timedelta(seconds=2), 1.0, 0.0),
        (START + timedelta(seconds=3), 1.0, 1.0),
        (START + timedelta(seconds=8), 1.0, 1.0),
    ]
    snapshots, labels = _evidence(rows)
    config = AnchorConfig(
        minimum_interval_seconds=5.0,
        directional_state_change_threshold=0.8,
        confidence_context_state_change_threshold=0.8,
    )

    first = build_anchored_training_view(
        snapshots, labels, origin_by_session={"real-session": "REAL"}, config=config
    )
    second = build_anchored_training_view(
        snapshots, labels, origin_by_session={"real-session": "REAL"}, config=config
    )

    assert first.to_json() == second.to_json()
    assert len(first.rows) == 4
    assert AnchorReason.INITIAL in first.rows[0].anchor_reasons
    assert AnchorReason.DIRECTIONAL_STATE_CHANGE in first.rows[1].anchor_reasons
    assert AnchorReason.CONFIDENCE_CONTEXT_STATE_CHANGE in first.rows[2].anchor_reasons
    assert AnchorReason.MINIMUM_INTERVAL in first.rows[3].anchor_reasons
    assert first.session_audits[0].median_anchor_spacing_seconds == 2.0
    assert first.session_audits[0].p95_anchor_spacing_seconds == pytest.approx(4.7)
    assert first.median_anchor_spacing_seconds == 2.0
    assert first.p95_anchor_spacing_seconds == pytest.approx(4.7)
    assert first.rows[0].source.session_id == "real-session"
    assert first.rows[0].long_outcome is LabelOutcome.SL
    assert first.rows[0].short_outcome is LabelOutcome.SL
    assert tuple(first.rows[0].directional_features.features) == V1_DIRECTIONAL_FEATURE_NAMES
    assert (
        tuple(first.rows[0].confidence_context_features.features)
        == V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
    )


def test_anchor_selection_is_causal_and_future_rows_do_not_change_prior_anchors() -> None:
    initial_rows = [(START, 0.0, 0.0), (START + timedelta(seconds=1), 0.0, 0.0)]
    later_row = (START + timedelta(seconds=2), 1.0, 1.0)
    initial_snapshots, initial_labels = _evidence(initial_rows)
    all_snapshots, all_labels = _evidence([*initial_rows, later_row])
    config = AnchorConfig(minimum_interval_seconds=5.0)

    initial = build_anchored_training_view(
        initial_snapshots, initial_labels, origin_by_session={"real-session": "REAL"}, config=config
    )
    extended = build_anchored_training_view(
        all_snapshots, all_labels, origin_by_session={"real-session": "REAL"}, config=config
    )

    assert [row.to_json() for row in extended.rows[: len(initial.rows)]] == [
        row.to_json() for row in initial.rows
    ]
    assert len(extended.rows) > len(initial.rows)


def test_finalized_outcomes_are_traceability_only_in_causal_configuration() -> None:
    with pytest.raises(AnchorViewError, match="cannot select rows from finalized outcome"):
        AnchorConfig(include_finalized_outcome_state_change=True)


def test_view_is_real_only_and_all_real_sessions_remain_represented() -> None:
    first = [(START, 0.0, 0.0)]
    second = [(START + timedelta(hours=1), 0.0, 0.0)]
    snapshots_one, labels_one = _evidence(first, "real-one")
    snapshots_two, labels_two = _evidence(second, "real-two")
    synthetic = _label(START, LabelSide.LONG, LabelOutcome.TP, 0, "synthetic")

    view = build_anchored_training_view(
        [*snapshots_one, *snapshots_two],
        [*labels_one, *labels_two, synthetic],
        origin_by_session={"real-one": "REAL", "real-two": "REAL", "synthetic": "SYNTHETIC"},
    )

    assert {row.source.session_id for row in view.rows} == {"real-one", "real-two"}
    assert [audit.session_id for audit in view.session_audits] == ["real-one", "real-two"]
    assert view.excluded_non_real_rows == 1
    assert view.raw_finalized_timestamp_rows == 2


def test_anchored_view_does_not_change_the_existing_v1_dataset_contract() -> None:
    snapshots, labels = _evidence([(START, 0.0, 0.0), (START + timedelta(seconds=1), 1.0, 1.0)])

    before = build_datasets(
        snapshots,
        labels,
        origin_by_session={"real-session": "REAL"},
        feature_schema_version=V1_FEATURE_SCHEMA_VERSION,
    )
    build_anchored_training_view(snapshots, labels, origin_by_session={"real-session": "REAL"})
    after = build_datasets(
        snapshots,
        labels,
        origin_by_session={"real-session": "REAL"},
        feature_schema_version=V1_FEATURE_SCHEMA_VERSION,
    )

    assert before.long.feature_names == after.long.feature_names
    assert before.long.timestamps_utc == after.long.timestamps_utc
    assert before.short.timestamps_utc == after.short.timestamps_utc
    assert before.long.features.tolist() == after.long.features.tolist()
    assert before.short.features.tolist() == after.short.features.tolist()
    assert before.long.targets.tolist() == after.long.targets.tolist()
    assert before.short.targets.tolist() == after.short.targets.tolist()
    assert before.long.sample_count == 2
    assert before.short.sample_count == 2
