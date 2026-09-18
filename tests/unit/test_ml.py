from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from sn1per.domain import FeatureSnapshot
from sn1per.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from sn1per.labels.contracts import LABEL_SCHEMA_VERSION, LabelOutcome, LabelSide, OpportunityLabel
from sn1per.ml import (
    InsufficientTrainingDataError,
    LoadedModel,
    ModelRegistry,
    RegistryError,
    XGBoostPredictor,
    build_datasets,
    load_model_bundle,
    split_temporal,
    train_baseline,
)


def _records(count: int = 36) -> tuple[list[FeatureSnapshot], list[OpportunityLabel]]:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    snapshots = []
    labels = []
    for index in range(count):
        timestamp = start + timedelta(minutes=index)
        snapshots.append(
            FeatureSnapshot(
                timestamp_utc=timestamp,
                feature_schema_version=FEATURE_SCHEMA_VERSION,
                numeric_features={
                    name: float((index * (position + 1)) % 11)
                    for position, name in enumerate(FEATURE_NAMES)
                },
                context_features={"symbol": "WING27"},
            )
        )
        outcome = LabelOutcome.TP if index % 2 else LabelOutcome.SL
        for side in (LabelSide.LONG, LabelSide.SHORT):
            labels.append(
                OpportunityLabel(
                    label_schema_version=LABEL_SCHEMA_VERSION,
                    timestamp_utc=timestamp,
                    side=side,
                    entry_price=100,
                    target_price=150 if side is LabelSide.LONG else 50,
                    stop_price=75 if side is LabelSide.LONG else 125,
                    outcome=outcome,
                    outcome_timestamp_utc=timestamp + timedelta(minutes=1),
                    time_to_outcome_seconds=60,
                    source_sequence=index,
                    symbol_context="WING27",
                    session_id="session-fixture",
                )
            )
    labels.extend(
        [
            OpportunityLabel(
                label_schema_version=LABEL_SCHEMA_VERSION,
                timestamp_utc=start,
                side=LabelSide.LONG,
                entry_price=100,
                target_price=150,
                stop_price=75,
                outcome=LabelOutcome.UNRESOLVED,
                outcome_timestamp_utc=None,
                time_to_outcome_seconds=None,
                source_sequence=100,
                symbol_context="WING27",
                session_id="session-fixture",
            ),
        ]
    )
    return snapshots, labels


def test_dataset_join_mapping_exclusion_and_temporal_split() -> None:
    snapshots, labels = _records()
    result = build_datasets(snapshots, labels)

    assert result.long.sample_count == result.short.sample_count == 36
    assert result.long.class_counts == {0: 18, 1: 18}
    assert result.excluded_outcome_counts[LabelOutcome.UNRESOLVED] == 1
    split = split_temporal(result.long)
    assert [part.sample_count for part in (split.train, split.validation, split.test)] == [21, 7, 8]
    assert split.train.timestamps_utc[-1] < split.validation.timestamps_utc[0]
    assert split.validation.timestamps_utc[-1] < split.test.timestamps_utc[0]
    assert set(split.train.timestamps_utc).isdisjoint(split.validation.timestamps_utc)
    assert set(split.train.timestamps_utc).isdisjoint(split.test.timestamps_utc)
    assert set(split.validation.timestamps_utc).isdisjoint(split.test.timestamps_utc)


def test_dataset_deduplicates_same_timestamp_using_source_order() -> None:
    snapshots, labels = _records(4)
    snapshots.append(snapshots[0])
    labels.append(labels[0])

    result = build_datasets(snapshots, labels)

    assert result.long.sample_count == result.short.sample_count == 4
    assert result.deduplicated_timestamp_count == 2


def test_baseline_models_train_independently_and_are_deterministic() -> None:
    snapshots, labels = _records()
    datasets = build_datasets(snapshots, labels)
    long_split = split_temporal(datasets.long)
    short_split = split_temporal(datasets.short)

    long_first = train_baseline(datasets.long, long_split, seed=7)
    long_second = train_baseline(datasets.long, long_split, seed=7)
    short_model = train_baseline(datasets.short, short_split, seed=7)

    assert long_first.side is LabelSide.LONG
    assert short_model.side is LabelSide.SHORT
    assert np.allclose(
        long_first.predictor.predict_probability(long_split.test.features),
        long_second.predictor.predict_probability(long_split.test.features),
    )
    assert long_first.metrics["test"]["brier_score"] >= 0
    assert "calibration" in short_model.metrics["validation"]


def test_training_requires_class_diversity() -> None:
    snapshots, labels = _records()
    only_sl = [label for label in labels if label.outcome is not LabelOutcome.TP]
    dataset = build_datasets(snapshots, only_sl).long
    with pytest.raises(InsufficientTrainingDataError, match="both TP and SL"):
        train_baseline(dataset, split_temporal(dataset))


def test_registry_writes_versioned_bundle_atomically(tmp_path: Path) -> None:
    snapshots, labels = _records()
    datasets = build_datasets(snapshots, labels)
    long_model = train_baseline(datasets.long, split_temporal(datasets.long))
    short_model = train_baseline(datasets.short, split_temporal(datasets.short))
    registry = ModelRegistry(tmp_path / "models")

    path = registry.register(
        [long_model, short_model], [datasets.long, datasets.short], model_id="fixture-001"
    )

    assert (path / "long.ubj").exists()
    assert (path / "short.ubj").exists()
    metadata = (path / "metadata.json").read_text(encoding="utf-8")
    assert '"dataset_schema_version": "dataset-v0"' in metadata
    assert '"active": false' in metadata
    with pytest.raises(RegistryError, match="already exists"):
        registry.register(
            [long_model, short_model],
            [datasets.long, datasets.short],
            model_id="fixture-001",
        )


def test_registered_bundle_loads_through_predictor_boundary(tmp_path: Path) -> None:
    snapshots, labels = _records()
    datasets = build_datasets(snapshots, labels)
    models = [
        train_baseline(dataset, split_temporal(dataset))
        for dataset in (datasets.long, datasets.short)
    ]
    path = ModelRegistry(tmp_path / "models").register(
        models, [datasets.long, datasets.short], model_id="load-001"
    )
    loaded = load_model_bundle(path)
    first = loaded.predict(snapshots[20])
    second = loaded.predict(snapshots[20])
    assert first == second
    assert first.model_id == "load-001"
    assert 0 <= first.p_long <= 1
    assert 0 <= first.p_short <= 1


def test_loaded_model_explains_both_boosters_in_margin_space(tmp_path: Path) -> None:
    snapshots, labels = _records()
    datasets = build_datasets(snapshots, labels)
    models = [
        train_baseline(dataset, split_temporal(dataset))
        for dataset in (datasets.long, datasets.short)
    ]
    path = ModelRegistry(tmp_path / "models").register(
        models, [datasets.long, datasets.short], model_id="explain-001"
    )
    loaded = load_model_bundle(path)
    prediction = loaded.predict(snapshots[20])
    long_channel, short_channel = loaded.explain(snapshots[20], prediction)

    assert long_channel is not None
    assert short_channel is not None
    for channel, probability in (
        (long_channel, prediction.p_long),
        (short_channel, prediction.p_short),
    ):
        assert channel.contribution_space == "log_odds"
        assert tuple(item.feature_name for item in channel.contributions) == FEATURE_NAMES
        assert channel.raw_margin == pytest.approx(channel.reconstructed_raw_margin)
        assert channel.probability == pytest.approx(probability)
        assert len(channel.top_positive_drivers) <= 5
        assert len(channel.top_negative_drivers) <= 5
        assert all(
            item.magnitude == pytest.approx(abs(item.contribution))
            for item in channel.contributions
        )


def test_unsupported_explanation_backend_fails_soft() -> None:
    class Estimator:
        def predict_proba(self, _features):
            return np.asarray([[0.4, 0.6]])

    snapshots, _ = _records(1)
    estimator = Estimator()
    loaded = LoadedModel(
        model_id="unsupported-explain",
        feature_names=FEATURE_NAMES,
        long=XGBoostPredictor(LabelSide.LONG, FEATURE_NAMES, estimator),
        short=XGBoostPredictor(LabelSide.SHORT, FEATURE_NAMES, estimator),
    )
    prediction = loaded.predict(snapshots[0])

    assert loaded.explain(snapshots[0], prediction) == (None, None)


def test_registry_activation_swaps_pointer_and_preserves_previous(tmp_path: Path) -> None:
    snapshots, labels = _records()
    datasets = build_datasets(snapshots, labels)
    models = [
        train_baseline(dataset, split_temporal(dataset))
        for dataset in (datasets.long, datasets.short)
    ]
    registry = ModelRegistry(tmp_path / "models")
    first = registry.register(models, [datasets.long, datasets.short], model_id="first")
    second = registry.register(models, [datasets.long, datasets.short], model_id="second")

    assert registry.activate(first) == first.resolve()
    assert registry.active() == first.resolve()
    assert registry.activate(second) == second.resolve()
    assert registry.active() == second.resolve()
    assert registry.previous_active() == first.resolve()
    summary = registry.lifecycle_summary()
    assert summary["active_model_id"] == "second"
    assert summary["previous_model_id"] == "first"
    assert summary["latest_candidate_id"] == "second"
    assert summary["total_promotion_count"] == 2
    assert summary["last_lifecycle_result"]["event"] == "ACTIVATED"
    assert summary["last_lifecycle_result"]["active_model_before"] == "first"
    assert summary["last_lifecycle_result"]["active_model_after"] == "second"


def test_registry_ignores_malformed_optional_lifecycle_record(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "models")
    registry.root.mkdir()
    registry.telemetry_path.write_text(
        '{"event":"REGISTERED","model_id":"valid"}\nnot-json\n', encoding="utf-8"
    )

    assert registry.telemetry() == ({"event": "REGISTERED", "model_id": "valid"},)
