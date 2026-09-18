from datetime import datetime, timedelta, timezone

import pytest

from sn1per.domain import (
    V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
    V1_DIRECTIONAL_FEATURE_NAMES,
    ConfidenceContextFeatureSet,
    ConfidenceQualityState,
    FeatureSnapshot,
    feature_views_from_snapshot,
)
from sn1per.features import V1_FEATURE_SCHEMA_VERSION
from sn1per.labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from sn1per.ml import (
    build_confidence_dataset,
    load_confidence_context_model,
    split_confidence_sessions,
    train_confidence_engine,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _records(session_count: int = 5, rows_per_session: int = 8):
    snapshots = []
    labels = []
    origins = {}
    for session_index in range(session_count):
        session = f"real-session-{session_index}"
        origins[session] = "REAL"
        for row_index in range(rows_per_session):
            index = session_index * rows_per_session + row_index
            timestamp = START + timedelta(hours=session_index, minutes=row_index)
            snapshots.append(
                FeatureSnapshot(
                    timestamp,
                    V1_FEATURE_SCHEMA_VERSION,
                    {
                        name: float(((index + position) % 9) - 4)
                        for position, name in enumerate(V1_CONFIDENCE_CONTEXT_FEATURE_NAMES)
                    },
                )
            )
            outcome = LabelOutcome.TP if index % 2 else LabelOutcome.SL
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
                        row_index,
                        "WING27",
                        session,
                    )
                )
    return snapshots, labels, origins


def test_confidence_dataset_is_real_only_and_context_only() -> None:
    snapshots, labels, origins = _records(3, 4)
    labels.append(
        OpportunityLabel(
            "labels-v0",
            snapshots[0].timestamp_utc,
            LabelSide.LONG,
            100.0,
            150.0,
            75.0,
            LabelOutcome.TP,
            snapshots[0].timestamp_utc + timedelta(minutes=1),
            60.0,
            1,
            "WING27",
            "synthetic-session",
        )
    )
    origins["synthetic-session"] = "SYNTHETIC"

    result = build_confidence_dataset(snapshots, labels, origin_by_session=origins)

    assert result.dataset.feature_names == V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
    assert set(result.dataset.origins) == {"REAL"}
    assert result.excluded_non_real_count == 1
    assert result.real_session_ids == (
        "real-session-0",
        "real-session-1",
        "real-session-2",
    )


def test_confidence_session_split_is_disjoint_and_chronological() -> None:
    snapshots, labels, origins = _records()
    dataset = build_confidence_dataset(snapshots, labels, origin_by_session=origins).dataset
    split = split_confidence_sessions(dataset)

    train = set(split.train.session_ids)
    validation = set(split.validation.session_ids)
    test = set(split.test.session_ids)
    assert train.isdisjoint(validation | test)
    assert validation.isdisjoint(test)
    assert split.train.timestamps_utc[-1] <= split.validation.timestamps_utc[0]
    assert split.validation.timestamps_utc[-1] <= split.test.timestamps_utc[0]


def test_confidence_model_is_side_neutral_and_explains_context_groups(tmp_path) -> None:
    snapshots, labels, origins = _records()
    dataset = build_confidence_dataset(snapshots, labels, origin_by_session=origins)

    trained = train_confidence_engine(dataset, model_id="confidence-test", seed=7)
    _, context = feature_views_from_snapshot(snapshots[-1], "prediction-test")
    confidence = trained.model.predict(context)
    channel = trained.model.explain(context, probability=confidence.confidence)
    forbidden = {"Trend", "Momentum", "VWAP", "Directional Price Structure"}

    assert confidence.model_id == "confidence-test"
    assert confidence.quality_state in tuple(ConfidenceQualityState)
    assert not hasattr(confidence, "direction")
    assert all(item.semantic_group.value not in forbidden for item in channel.contributions)
    assert trained.report["validation_gates"]["side_feature_present"] is False
    assert trained.report["validation_gates"]["direction_output_present"] is False

    bundle = trained.model.save(tmp_path / "confidence-test")
    loaded = load_confidence_context_model(bundle)
    assert loaded.predict(context) == confidence
    assert loaded.predict(context).to_json() == confidence.to_json()


def test_confidence_prediction_does_not_use_prediction_id_or_side() -> None:
    snapshots, labels, origins = _records(5, 8)
    dataset = build_confidence_dataset(snapshots, labels, origin_by_session=origins)
    model = train_confidence_engine(dataset, model_id="confidence-test", seed=7).model
    features = dict(
        zip(V1_CONFIDENCE_CONTEXT_FEATURE_NAMES, dataset.dataset.features[0], strict=True)
    )

    first = model.predict(ConfidenceContextFeatureSet(START, "LONG-record", features))
    second = model.predict(ConfidenceContextFeatureSet(START, "SHORT-record", features))

    assert first.confidence == second.confidence
    assert first.opportunity_quality == second.opportunity_quality
    assert first.to_dict()["prediction_id"] != second.to_dict()["prediction_id"]


def test_confidence_view_rejects_directional_features() -> None:
    assert V1_DIRECTIONAL_FEATURE_NAMES
    with pytest.raises(ValueError, match="not owned by CONFIDENCE_CONTEXT"):
        ConfidenceContextFeatureSet(START, "bad", {V1_DIRECTIONAL_FEATURE_NAMES[0]: 0.0})


def test_confidence_split_requires_three_sessions() -> None:
    snapshots, labels, origins = _records(2, 4)
    dataset = build_confidence_dataset(snapshots, labels, origin_by_session=origins).dataset
    with pytest.raises(ValueError, match="three sessions"):
        split_confidence_sessions(dataset)
