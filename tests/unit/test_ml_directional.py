from datetime import datetime, timedelta, timezone

import pytest

from sn1per.domain import DirectionalFeatureSet, FeatureSnapshot
from sn1per.features import V1_DIRECTIONAL_FEATURE_NAMES
from sn1per.labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from sn1per.ml import (
    DirectionalDatasetError,
    build_directional_datasets,
    load_directional_core,
    split_directional_sessions,
    train_directional_core,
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
                    "features-v1",
                    {
                        name: float(((index + position) % 7) - 3)
                        for position, name in enumerate(V1_DIRECTIONAL_FEATURE_NAMES)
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


def test_directional_dataset_is_real_only_and_projects_only_directional_features() -> None:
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

    result = build_directional_datasets(snapshots, labels, origin_by_session=origins)

    assert result.long.feature_names == V1_DIRECTIONAL_FEATURE_NAMES
    assert result.short.feature_names == V1_DIRECTIONAL_FEATURE_NAMES
    assert set(result.long.origins) == {"REAL"}
    assert result.excluded_non_real_count == 1
    assert result.real_session_ids == ("real-session-0", "real-session-1", "real-session-2")


def test_directional_session_split_has_no_session_overlap_or_temporal_leakage() -> None:
    snapshots, labels, origins = _records()
    result = build_directional_datasets(snapshots, labels, origin_by_session=origins)
    split = split_directional_sessions(result.long)

    train = set(split.train.session_ids)
    validation = set(split.validation.session_ids)
    test = set(split.test.session_ids)
    assert train.isdisjoint(validation | test)
    assert validation.isdisjoint(test)
    assert split.train.timestamps_utc[-1] <= split.validation.timestamps_utc[0]
    assert split.validation.timestamps_utc[-1] <= split.test.timestamps_utc[0]


def test_directional_core_training_predicts_uncertain_and_explains_directional_groups(tmp_path):
    snapshots, labels, origins = _records(5, 8)
    datasets = build_directional_datasets(snapshots, labels, origin_by_session=origins)

    trained = train_directional_core(datasets, model_id="directional-test", seed=7)
    view = DirectionalFeatureSet(
        snapshots[-1].timestamp_utc,
        "prediction-test",
        snapshots[-1].numeric_features,
    )
    prediction = trained.model.predict(view)
    long_channel, short_channel = trained.model.explain(view, prediction)
    allowed_groups = {
        "Trend",
        "Momentum",
        "VWAP",
        "Directional Price Structure",
    }

    assert prediction.model_id == "directional-test"
    assert prediction.feature_schema_version == "features-v1"
    assert prediction.directional_edge == pytest.approx(
        prediction.p_long_core - prediction.p_short_core
    )
    assert all(item.semantic_group.value in allowed_groups for item in long_channel.contributions)
    assert all(
        item.semantic_group.value in allowed_groups for item in short_channel.contributions
    )
    assert "Session Context" not in {
        item.semantic_group.value
        for item in long_channel.contributions + short_channel.contributions
    }
    assert trained.report["validation_gates"]["real_only"] is True
    assert trained.report["session_aware_validation"]["LONG"]["overlap"] is False

    bundle = trained.model.save(tmp_path / "directional-test")
    loaded = load_directional_core(bundle)
    assert loaded.predict(view) == prediction


def test_directional_model_rejects_context_features() -> None:
    with pytest.raises(ValueError, match="not owned by DIRECTIONAL"):
        DirectionalFeatureSet(
            START,
            "bad",
            {"normalized_session_progress": 0.5},
        )


def test_directional_split_requires_three_sessions() -> None:
    snapshots, labels, origins = _records(2, 4)
    result = build_directional_datasets(snapshots, labels, origin_by_session=origins)
    with pytest.raises(DirectionalDatasetError, match="three sessions"):
        split_directional_sessions(result.long)
