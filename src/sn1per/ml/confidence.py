"""Candidate-only Intelligence V2 Confidence / Context Engine.

The target is side-neutral finalized setup quality: ``1`` for a finalized TP
label and ``0`` for a finalized SL label.  The engine receives both sides'
records, but receives no side column or directional feature and can emit only
``SetupConfidence``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Iterable, Mapping

import numpy as np

from ..domain import (
    V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
    ConfidenceContextFeatureSet,
    ConfidenceQualityState,
    ExplanationChannel,
    ExplanationFeatureGroup,
    FeatureDriver,
    FeatureSnapshot,
    SetupConfidence,
)
from ..features.schema import V1_FEATURE_SCHEMA_VERSION
from ..labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from .dataset import BinaryDataset, TemporalSplit
from .predictor import PredictorLoadError, XGBoostPredictor, train_baseline

CONFIDENCE_CORE_SCHEMA_VERSION = "confidence-context-v1"
CONFIDENCE_DATASET_SCHEMA_VERSION = "confidence-dataset-v1"
CONFIDENCE_TARGET_DEFINITION = "finalized REAL TP=1 and finalized REAL SL=0, side-neutral"
CONFIDENCE_LOW_THRESHOLD = 1 / 3
CONFIDENCE_HIGH_THRESHOLD = 2 / 3


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        raise ConfidenceDatasetError("timestamps must be timezone-aware")
    return timestamp.astimezone(timezone.utc)


class ConfidenceEngineError(ValueError):
    """Raised when a confidence candidate cannot be built or served safely."""


class ConfidenceDatasetError(ConfidenceEngineError):
    """Raised when REAL confidence samples cannot form a safe dataset."""


@dataclass(frozen=True, slots=True)
class ConfidenceDataset:
    feature_names: tuple[str, ...]
    features: np.ndarray
    targets: np.ndarray
    timestamps_utc: tuple[datetime, ...]
    session_ids: tuple[str, ...]
    source_sides: tuple[LabelSide, ...]
    outcomes: tuple[LabelOutcome, ...]
    origins: tuple[str, ...]

    @property
    def sample_count(self) -> int:
        return int(self.targets.shape[0])

    @property
    def class_counts(self) -> dict[int, int]:
        return {value: int(np.sum(self.targets == value)) for value in (0, 1)}


@dataclass(frozen=True, slots=True)
class ConfidenceDatasetBuildResult:
    dataset: ConfidenceDataset
    real_session_ids: tuple[str, ...]
    excluded_non_real_count: int
    excluded_non_real_by_origin: dict[str, int]
    excluded_outcome_counts: dict[str, int]
    skipped_missing_feature_count: int
    skipped_missing_snapshot_count: int


@dataclass(frozen=True, slots=True)
class ConfidenceSessionSplit:
    train: ConfidenceDataset
    validation: ConfidenceDataset
    test: ConfidenceDataset


@dataclass(frozen=True, slots=True)
class ConfidenceTrainingResult:
    model: "ConfidenceContextModel"
    dataset: ConfidenceDatasetBuildResult
    split: ConfidenceSessionSplit
    report: dict[str, Any]


def build_confidence_dataset(
    snapshots: Iterable[FeatureSnapshot],
    labels: Iterable[OpportunityLabel],
    *,
    origin_by_session: Mapping[str, str],
) -> ConfidenceDatasetBuildResult:
    """Build a side-neutral quality dataset from finalized REAL outcomes."""
    if not origin_by_session:
        raise ConfidenceDatasetError("explicit session origins are required")
    snapshot_by_timestamp: dict[datetime, FeatureSnapshot] = {}
    duplicate_snapshots = 0
    for snapshot in snapshots:
        timestamp = _utc(snapshot.timestamp_utc)
        if timestamp in snapshot_by_timestamp:
            duplicate_snapshots += 1
            continue
        snapshot_by_timestamp[timestamp] = snapshot

    rows: list[tuple[datetime, str, int | None, list[float], int, LabelSide, LabelOutcome]] = []
    excluded_origin: dict[str, int] = {}
    excluded_outcome = {outcome.value: 0 for outcome in LabelOutcome}
    missing_features = 0
    missing_snapshots = 0
    seen: set[tuple[datetime, str, LabelSide]] = set()
    for label in labels:
        session_id = label.session_id
        origin = origin_by_session.get(session_id or "", "UNKNOWN")
        if origin != "REAL":
            excluded_origin[origin] = excluded_origin.get(origin, 0) + 1
            continue
        if label.outcome not in (LabelOutcome.TP, LabelOutcome.SL):
            excluded_outcome[label.outcome.value] += 1
            continue
        timestamp = _utc(label.timestamp_utc)
        snapshot = snapshot_by_timestamp.get(timestamp)
        if snapshot is None:
            missing_snapshots += 1
            continue
        if snapshot.feature_schema_version != V1_FEATURE_SCHEMA_VERSION:
            raise ConfidenceDatasetError("confidence engine requires features-v1 snapshots")
        if any(
            name not in snapshot.numeric_features
            or not math.isfinite(float(snapshot.numeric_features[name]))
            for name in V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
        ):
            missing_features += 1
            continue
        if session_id is None:
            raise ConfidenceDatasetError("REAL labels require a session_id")
        key = (timestamp, session_id, label.side)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            (
                timestamp,
                session_id,
                label.source_sequence,
                [
                    float(snapshot.numeric_features[name])
                    for name in V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
                ],
                1 if label.outcome is LabelOutcome.TP else 0,
                label.side,
                label.outcome,
            )
        )
    rows.sort(key=lambda row: (row[0], row[1], row[2] is None, row[2] or -1, row[5].value))
    dataset = ConfidenceDataset(
        feature_names=V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
        features=np.asarray([row[3] for row in rows], dtype=np.float64).reshape(
            (-1, len(V1_CONFIDENCE_CONTEXT_FEATURE_NAMES))
        ),
        targets=np.asarray([row[4] for row in rows], dtype=np.int64),
        timestamps_utc=tuple(row[0] for row in rows),
        session_ids=tuple(row[1] for row in rows),
        source_sides=tuple(row[5] for row in rows),
        outcomes=tuple(row[6] for row in rows),
        origins=tuple("REAL" for _ in rows),
    )
    return ConfidenceDatasetBuildResult(
        dataset=dataset,
        real_session_ids=tuple(sorted(set(dataset.session_ids))),
        excluded_non_real_count=sum(excluded_origin.values()),
        excluded_non_real_by_origin=dict(sorted(excluded_origin.items())),
        excluded_outcome_counts=excluded_outcome,
        skipped_missing_feature_count=missing_features,
        skipped_missing_snapshot_count=missing_snapshots + duplicate_snapshots,
    )


def build_real_confidence_dataset_from_experience(
    root: str | Path = "data",
) -> ConfidenceDatasetBuildResult:
    """Load compatible REAL V1 opportunities and finalized labels only."""
    snapshots, labels, sessions = read_real_v1_experience(root)
    return build_confidence_dataset(
        snapshots,
        labels,
        origin_by_session={session: "REAL" for session in sorted(sessions)},
    )


def split_confidence_sessions(
    dataset: ConfidenceDataset,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> ConfidenceSessionSplit:
    """Split complete sessions chronologically without session overlap."""
    if dataset.feature_names != V1_CONFIDENCE_CONTEXT_FEATURE_NAMES:
        raise ConfidenceDatasetError("dataset is not a confidence/context feature dataset")
    starts: dict[str, datetime] = {}
    for timestamp, session in zip(dataset.timestamps_utc, dataset.session_ids, strict=True):
        starts[session] = min(starts.get(session, timestamp), timestamp)
    sessions = [
        session for session, _ in sorted(starts.items(), key=lambda item: (item[1], item[0]))
    ]
    if len(sessions) < 3:
        raise ConfidenceDatasetError("at least three sessions are required for validation")
    train_count = max(1, int(len(sessions) * train_fraction))
    validation_count = max(1, int(len(sessions) * validation_fraction))
    if train_count + validation_count >= len(sessions):
        validation_count = len(sessions) - train_count - 1
    if validation_count < 1:
        train_count = len(sessions) - 2
        validation_count = 1
    partitions = (
        frozenset(sessions[:train_count]),
        frozenset(sessions[train_count : train_count + validation_count]),
        frozenset(sessions[train_count + validation_count :]),
    )

    def subset(allowed: frozenset[str]) -> ConfidenceDataset:
        indexes = [index for index, session in enumerate(dataset.session_ids) if session in allowed]
        return ConfidenceDataset(
            dataset.feature_names,
            dataset.features[indexes],
            dataset.targets[indexes],
            tuple(dataset.timestamps_utc[index] for index in indexes),
            tuple(dataset.session_ids[index] for index in indexes),
            tuple(dataset.source_sides[index] for index in indexes),
            tuple(dataset.outcomes[index] for index in indexes),
            tuple(dataset.origins[index] for index in indexes),
        )

    split = ConfidenceSessionSplit(*(subset(partition) for partition in partitions))
    if not all(part.sample_count for part in (split.train, split.validation, split.test)):
        raise ConfidenceDatasetError("session split produced an empty partition")
    if split.train.timestamps_utc[-1] > split.validation.timestamps_utc[0]:
        raise ConfidenceDatasetError("confidence validation is not chronological")
    if split.validation.timestamps_utc[-1] > split.test.timestamps_utc[0]:
        raise ConfidenceDatasetError("confidence test is not chronological")
    return split


@dataclass(slots=True)
class ConfidenceContextModel:
    """Single side-neutral probability model for setup quality."""

    model_id: str
    predictor: XGBoostPredictor
    feature_names: tuple[str, ...] = V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
    feature_schema_version: str = V1_FEATURE_SCHEMA_VERSION
    model_version: str | None = None
    model_maturity: str = "CANDIDATE"

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ConfidenceEngineError("confidence model_id must not be empty")
        if self.feature_names != V1_CONFIDENCE_CONTEXT_FEATURE_NAMES:
            raise ConfidenceEngineError("confidence model feature names are not the V2 list")
        if self.feature_schema_version != V1_FEATURE_SCHEMA_VERSION:
            raise ConfidenceEngineError("confidence engine requires features-v1")
        if self.predictor.feature_names != self.feature_names:
            raise ConfidenceEngineError("confidence model schema does not match predictor")
        if self.model_version is None:
            self.model_version = self.model_id

    def _vector(self, features: ConfidenceContextFeatureSet) -> np.ndarray:
        if not isinstance(features, ConfidenceContextFeatureSet):
            raise TypeError("Confidence Engine requires ConfidenceContextFeatureSet")
        if features.feature_schema_version != self.feature_schema_version:
            raise ConfidenceEngineError("confidence feature schema does not match the model")
        try:
            vector = np.asarray(
                [[float(features.features[name]) for name in self.feature_names]], dtype=np.float64
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfidenceEngineError("confidence features are incomplete") from exc
        if not np.isfinite(vector).all():
            raise ConfidenceEngineError("confidence features must be finite")
        return vector

    def _probability(self, features: ConfidenceContextFeatureSet) -> float:
        probability = float(self.predictor.predict_probability(self._vector(features))[0])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ConfidenceEngineError("confidence probability is invalid")
        return probability

    def predict(self, features: ConfidenceContextFeatureSet) -> SetupConfidence:
        """Return quality only; this method has no direction or side output."""
        probability = self._probability(features)
        channel = self.explain(features, probability=probability)
        group_quality = _group_quality(channel, probability)
        drivers = _confidence_drivers(features, channel)
        return SetupConfidence(
            prediction_id=features.prediction_id,
            timestamp_utc=features.timestamp_utc,
            confidence=probability,
            opportunity_quality=probability,
            market_regime=_market_regime(features),
            volume_quality=group_quality[ExplanationFeatureGroup.VOLUME.value],
            liquidity_quality=group_quality[ExplanationFeatureGroup.LIQUIDITY.value],
            candle_quality=group_quality[ExplanationFeatureGroup.CANDLE_STRUCTURE.value],
            microstructure_quality=group_quality[ExplanationFeatureGroup.MICROSTRUCTURE.value],
            volatility_quality=group_quality[ExplanationFeatureGroup.VOLATILITY.value],
            session_context_quality=group_quality[ExplanationFeatureGroup.SESSION_CONTEXT.value],
            confidence_drivers=drivers,
            quality_state=_quality_state(probability),
            model_id=self.model_id,
            feature_schema_version=self.feature_schema_version,
            model_version=self.model_version,
        )

    def explain(
        self,
        features: ConfidenceContextFeatureSet,
        *,
        probability: float | None = None,
        top_n: int = 5,
    ) -> ExplanationChannel:
        """Return one side-neutral explanation with confidence groups only."""
        vector = self._vector(features)
        value = self._probability(features) if probability is None else probability
        try:
            channel = self.predictor.explain(vector, reported_probability=value, top_n=top_n)
        except Exception as exc:
            raise ConfidenceEngineError("confidence model cannot provide explanation") from exc
        return _confidence_channel(channel)

    def model_size_bytes(self) -> int:
        return len(self.predictor.estimator.get_booster().save_raw())

    def save(self, path: str | Path) -> Path:
        """Persist a candidate bundle without any ACTIVE-model operation."""
        destination = Path(path)
        if destination.exists():
            raise ConfidenceEngineError(f"confidence candidate already exists: {destination}")
        destination.mkdir(parents=True)
        try:
            self.predictor.estimator.save_model(destination / "confidence.ubj")
            metadata = {
                "confidence_core_schema_version": CONFIDENCE_CORE_SCHEMA_VERSION,
                "dataset_schema_version": CONFIDENCE_DATASET_SCHEMA_VERSION,
                "model_id": self.model_id,
                "model_version": self.model_version,
                "model_maturity": self.model_maturity,
                "feature_schema_version": self.feature_schema_version,
                "feature_names": list(self.feature_names),
                "target_definition": CONFIDENCE_TARGET_DEFINITION,
            }
            (destination / "metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
            )
        except Exception:
            for child in destination.iterdir():
                child.unlink()
            destination.rmdir()
            raise
        return destination


def load_confidence_context_model(path: str | Path) -> ConfidenceContextModel:
    """Load a V2 confidence candidate without consulting ACTIVE."""
    bundle = Path(path)
    try:
        metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        if metadata["confidence_core_schema_version"] != CONFIDENCE_CORE_SCHEMA_VERSION:
            raise ConfidenceEngineError("unsupported confidence bundle schema")
        feature_names = tuple(str(name) for name in metadata["feature_names"])
        if feature_names != V1_CONFIDENCE_CONTEXT_FEATURE_NAMES:
            raise ConfidenceEngineError("confidence bundle feature names are incompatible")
        from xgboost import XGBClassifier

        estimator = XGBClassifier(n_jobs=1)
        estimator.load_model(bundle / "confidence.ubj")
        return ConfidenceContextModel(
            model_id=str(metadata["model_id"]),
            predictor=XGBoostPredictor(LabelSide.LONG, feature_names, estimator),
            feature_names=feature_names,
            feature_schema_version=str(metadata["feature_schema_version"]),
            model_version=str(metadata.get("model_version") or metadata["model_id"]),
            model_maturity=str(metadata.get("model_maturity", "CANDIDATE")),
        )
    except ConfidenceEngineError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, ImportError) as exc:
        raise PredictorLoadError(f"could not load confidence bundle: {bundle}") from exc


def train_confidence_engine(
    dataset: ConfidenceDatasetBuildResult,
    *,
    model_id: str,
    seed: int = 7,
    target_points: float = 50,
    stop_points: float = 25,
) -> ConfidenceTrainingResult:
    """Train one side-neutral REAL setup-quality model."""
    if any(origin != "REAL" for origin in dataset.dataset.origins):
        raise ConfidenceDatasetError("confidence engine training accepts REAL samples only")
    split = split_confidence_sessions(dataset.dataset)
    binary = _binary_dataset(dataset.dataset)
    binary_split = TemporalSplit(
        _binary_dataset(split.train),
        _binary_dataset(split.validation),
        _binary_dataset(split.test),
    )
    trained = train_baseline(binary, binary_split, seed=seed)
    model = ConfidenceContextModel(model_id=model_id, predictor=trained.predictor)
    report = _training_report(
        model,
        dataset,
        split,
        trained.metrics,
        target_points=target_points,
        stop_points=stop_points,
    )
    return ConfidenceTrainingResult(model, dataset, split, report)


def _binary_dataset(dataset: ConfidenceDataset) -> BinaryDataset:
    return BinaryDataset(
        side=LabelSide.LONG,
        feature_names=dataset.feature_names,
        features=dataset.features,
        targets=dataset.targets,
        timestamps_utc=dataset.timestamps_utc,
        session_ids=dataset.session_ids,
        source_sequences=tuple(range(dataset.sample_count)),
        origins=dataset.origins,
        feature_schema_version=V1_FEATURE_SCHEMA_VERSION,
    )


def _training_report(
    model: ConfidenceContextModel,
    dataset: ConfidenceDatasetBuildResult,
    split: ConfidenceSessionSplit,
    metrics: Mapping[str, Any],
    *,
    target_points: float,
    stop_points: float,
) -> dict[str, Any]:
    distribution = _confidence_distribution(model, split.test)
    return {
        "report_schema_version": CONFIDENCE_CORE_SCHEMA_VERSION,
        "candidate_model_id": model.model_id,
        "feature_schema_version": model.feature_schema_version,
        "confidence_feature_names": list(model.feature_names),
        "target_definition": CONFIDENCE_TARGET_DEFINITION,
        "quality_state_thresholds": {
            "LOW": CONFIDENCE_LOW_THRESHOLD,
            "HIGH": CONFIDENCE_HIGH_THRESHOLD,
        },
        "dataset_session_coverage": {
            "real_session_count": len(dataset.real_session_ids),
            "real_session_ids": list(dataset.real_session_ids),
            "sample_count": dataset.dataset.sample_count,
            "class_counts": dataset.dataset.class_counts,
            "excluded_non_real_count": dataset.excluded_non_real_count,
            "excluded_non_real_by_origin": dataset.excluded_non_real_by_origin,
            "excluded_outcome_counts": dataset.excluded_outcome_counts,
            "skipped_missing_feature_count": dataset.skipped_missing_feature_count,
            "skipped_missing_snapshot_count": dataset.skipped_missing_snapshot_count,
        },
        "metrics": {partition: _metric_summary(value) for partition, value in metrics.items()},
        "confidence_distribution": distribution,
        "quality_band_validation": _band_validation(
            split.test, distribution["probabilities"], target_points, stop_points
        ),
        "long_short_independence": _side_independence(split.test, distribution["probabilities"]),
        "session_aware_validation": {
            "train_sessions": sorted(set(split.train.session_ids)),
            "validation_sessions": sorted(set(split.validation.session_ids)),
            "test_sessions": sorted(set(split.test.session_ids)),
            "overlap": _split_overlap(split),
        },
        "semantic_group_usage": _group_usage(model.predictor),
        "performance": _performance_report(model, split.test),
        "validation_gates": {
            "real_only": all(origin == "REAL" for origin in dataset.dataset.origins),
            "session_overlap": _split_overlap(split),
            "target_has_both_classes": len(dataset.dataset.class_counts) == 2
            and all(dataset.dataset.class_counts.values()),
            "side_feature_present": False,
            "direction_output_present": False,
        },
    }


def _confidence_distribution(
    model: ConfidenceContextModel, dataset: ConfidenceDataset
) -> dict[str, Any]:
    probabilities = model.predictor.predict_probability(dataset.features)
    states = [_quality_state(float(value)) for value in probabilities]
    counts = {state.value: states.count(state) for state in ConfidenceQualityState}
    return {
        "sample_count": dataset.sample_count,
        "probabilities": [float(value) for value in probabilities],
        "summary": _distribution(probabilities),
        "quality_state_counts": counts,
        "quality_state_rates": {
            state: count / dataset.sample_count for state, count in counts.items()
        },
        "per_session": _per_session_distribution(dataset, probabilities),
    }


def _band_validation(
    dataset: ConfidenceDataset,
    probabilities: list[float],
    target_points: float,
    stop_points: float,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for state in ConfidenceQualityState:
        indexes = [
            index for index, value in enumerate(probabilities) if _quality_state(value) is state
        ]
        targets = dataset.targets[indexes]
        tp_rate = float(np.mean(targets)) if len(indexes) else None
        output[state.value] = {
            "finalized_sample_count": len(indexes),
            "tp_before_sl_rate": tp_rate,
            "expectancy": (
                tp_rate * target_points - (1 - tp_rate) * stop_points
                if tp_rate is not None
                else None
            ),
            "ambiguous_or_censored_count": 0,
        }
    return output


def _side_independence(dataset: ConfidenceDataset, probabilities: list[float]) -> dict[str, Any]:
    output: dict[str, Any] = {"side_feature_present": False, "sides": {}}
    for side in (LabelSide.LONG, LabelSide.SHORT):
        indexes = [index for index, value in enumerate(dataset.source_sides) if value is side]
        values = np.asarray([probabilities[index] for index in indexes], dtype=np.float64)
        output["sides"][side.value] = {
            "sample_count": len(indexes),
            "confidence": _distribution(values) if len(values) else {},
            "tp_before_sl_rate": float(np.mean(dataset.targets[indexes])) if len(indexes) else None,
        }
    long_mean = output["sides"]["LONG"].get("confidence", {}).get("mean")
    short_mean = output["sides"]["SHORT"].get("confidence", {}).get("mean")
    output["mean_confidence_gap_long_minus_short"] = (
        long_mean - short_mean if long_mean is not None and short_mean is not None else None
    )
    return output


def _per_session_distribution(
    dataset: ConfidenceDataset, probabilities: np.ndarray
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for session in sorted(set(dataset.session_ids)):
        indexes = [index for index, value in enumerate(dataset.session_ids) if value == session]
        values = probabilities[indexes]
        output[session] = {
            "sample_count": len(indexes),
            "confidence": _distribution(values),
            "quality_state_counts": {
                state.value: sum(
                    _quality_state(float(values[index])) is state
                    for index in range(len(values))
                )
                for state in ConfidenceQualityState
            },
        }
    return output


def _group_usage(model: XGBoostPredictor) -> dict[str, Any]:
    groups = {group.value: [] for group in _CONFIDENCE_GROUP_ORDER}
    gain = _importance(model, "gain")
    split_count = _importance(model, "weight")
    total_gain = sum(gain.values())
    for feature in V1_CONFIDENCE_CONTEXT_FEATURE_NAMES:
        group = _confidence_group(feature).value
        groups[group].append(
            {
                "feature": feature,
                "used": bool(split_count.get(feature, 0) or gain.get(feature, 0.0)),
                "split_count": int(split_count.get(feature, 0)),
                "aggregate_gain": float(gain.get(feature, 0.0)),
                "contribution_share": gain.get(feature, 0.0) / total_gain if total_gain else 0.0,
            }
        )
    return {
        group: {
            "available_features": [item["feature"] for item in items],
            "used_features": [item["feature"] for item in items if item["used"]],
            "used_feature_count": sum(item["used"] for item in items),
            "split_count": sum(item["split_count"] for item in items),
            "aggregate_gain": sum(item["aggregate_gain"] for item in items),
            "contribution_share": sum(item["contribution_share"] for item in items),
            "features": items,
        }
        for group, items in groups.items()
    }


def _importance(model: XGBoostPredictor, importance_type: str) -> dict[str, float]:
    try:
        raw = model.estimator.get_booster().get_score(importance_type=importance_type)
    except Exception:
        return {}
    output = {}
    for key, value in raw.items():
        if key in model.feature_names:
            name = key
        elif key.startswith("f") and key[1:].isdigit() and int(key[1:]) < len(model.feature_names):
            name = model.feature_names[int(key[1:])]
        else:
            continue
        output[name] = float(value)
    return output


def _confidence_channel(channel: ExplanationChannel) -> ExplanationChannel:
    def rewrite(item):
        return replace(item, semantic_group=_confidence_group(item.feature_name))

    return replace(
        channel,
        contributions=tuple(rewrite(item) for item in channel.contributions),
        top_positive_drivers=tuple(rewrite(item) for item in channel.top_positive_drivers),
        top_negative_drivers=tuple(rewrite(item) for item in channel.top_negative_drivers),
    )


def _group_quality(channel: ExplanationChannel, fallback: float) -> dict[str, float]:
    base = float(channel.base_contribution or 0.0)
    values = {group.value: 0.0 for group in _CONFIDENCE_GROUP_ORDER}
    for item in channel.contributions:
        if item.contribution is not None:
            values[item.semantic_group.value] += float(item.contribution)
    return {group: _sigmoid(base + contribution) for group, contribution in values.items()} | {
        "_fallback": fallback
    }


def _confidence_drivers(
    features: ConfidenceContextFeatureSet, channel: ExplanationChannel
) -> tuple[FeatureDriver, ...]:
    items = sorted(
        (item for item in channel.contributions if item.contribution is not None),
        key=lambda item: (-abs(float(item.contribution)), item.feature_name),
    )[:5]
    return tuple(
        FeatureDriver(
            item.feature_name,
            float(features.features[item.feature_name]),
            float(item.contribution),
        )
        for item in items
    )


def _confidence_group(name: str) -> ExplanationFeatureGroup:
    if name in {"volume_relative_20", "volume_acceleration_1_norm"}:
        return ExplanationFeatureGroup.VOLUME
    if name in {
        "liquidity_activity_regime",
        "relative_volume_by_time",
        "relative_tick_rate_by_time",
    }:
        return ExplanationFeatureGroup.LIQUIDITY
    if name in {"breakout_rejection", "pullback_depth_norm"}:
        return ExplanationFeatureGroup.MARKET_STRUCTURE
    if name in {
        "body_size_norm", "candle_range_norm", "upper_wick_norm", "lower_wick_norm",
        "body_range_ratio", "close_position_in_range", "candle_direction", "range_expansion",
        "consecutive_direction", "candle_range_vs_volatility", "candle_sequence_direction",
        "candle_sequence_consistency",
    }:
        return ExplanationFeatureGroup.CANDLE_STRUCTURE
    if name in {
        "spread_norm",
        "tick_rate_10",
        "tick_velocity_10",
        "up_down_balance_10",
        "tick_imbalance_10",
        "relative_spread_by_time",
    }:
        return ExplanationFeatureGroup.MICROSTRUCTURE
    if name in {
        "realized_volatility_10",
        "volatility_regime",
        "compression_expansion",
        "relative_volatility_by_time",
        "relative_range_by_time",
    }:
        return ExplanationFeatureGroup.VOLATILITY
    return ExplanationFeatureGroup.SESSION_CONTEXT


_CONFIDENCE_GROUP_ORDER = (
    ExplanationFeatureGroup.VOLUME,
    ExplanationFeatureGroup.LIQUIDITY,
    ExplanationFeatureGroup.CANDLE_STRUCTURE,
    ExplanationFeatureGroup.MARKET_STRUCTURE,
    ExplanationFeatureGroup.MICROSTRUCTURE,
    ExplanationFeatureGroup.VOLATILITY,
    ExplanationFeatureGroup.SESSION_CONTEXT,
)


def _market_regime(features: ConfidenceContextFeatureSet) -> str:
    value = features.features.get("liquidity_activity_regime")
    if value is None:
        return "UNAVAILABLE"
    regimes = {0.0: "QUIET", 1.0: "NORMAL", 2.0: "ACTIVE", 3.0: "EXTREME"}
    return regimes.get(float(value), "UNAVAILABLE")


def _quality_state(value: float) -> ConfidenceQualityState:
    if value < CONFIDENCE_LOW_THRESHOLD:
        return ConfidenceQualityState.LOW
    if value >= CONFIDENCE_HIGH_THRESHOLD:
        return ConfidenceQualityState.HIGH
    return ConfidenceQualityState.MEDIUM


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def _metric_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    calibration = metrics.get("calibration", {})
    return {
        "sample_count": metrics.get("sample_count"),
        "brier": metrics.get("brier_score"),
        "calibration_gap": calibration.get("absolute_rate_gap"),
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
    }


def _distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def _split_overlap(split: ConfidenceSessionSplit) -> bool:
    partitions = [
        set(split.train.session_ids),
        set(split.validation.session_ids),
        set(split.test.session_ids),
    ]
    return bool(
        partitions[0] & partitions[1]
        or partitions[0] & partitions[2]
        or partitions[1] & partitions[2]
    )


def _performance_report(
    model: ConfidenceContextModel, dataset: ConfidenceDataset
) -> dict[str, Any]:
    if not dataset.sample_count:
        return {"inference_latency_ms": {}, "explanation_latency_ms": {}, "model_size_bytes": None}
    count = min(dataset.sample_count, 32)
    views = tuple(
        ConfidenceContextFeatureSet(
            dataset.timestamps_utc[index],
            f"confidence-benchmark-{index}",
            dict(zip(model.feature_names, dataset.features[index], strict=True)),
        )
        for index in range(count)
    )
    inference = []
    explanations = []
    predictions = []
    for view in views:
        started = perf_counter_ns()
        prediction = model.predict(view)
        inference.append((perf_counter_ns() - started) / 1_000_000)
        predictions.append((view, prediction))
    for view, prediction in predictions[: min(8, len(predictions))]:
        started = perf_counter_ns()
        model.explain(view, probability=prediction.confidence)
        explanations.append((perf_counter_ns() - started) / 1_000_000)
    return {
        "inference_latency_ms": _latency_percentiles(inference),
        "explanation_latency_ms": _latency_percentiles(explanations),
        "model_size_bytes": model.model_size_bytes(),
    }


def _latency_percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def read_real_v1_experience(
    root: str | Path,
) -> tuple[list[FeatureSnapshot], list[OpportunityLabel], set[str]]:
    base = Path(root) / "experience"
    snapshots: list[FeatureSnapshot] = []
    sessions: set[str] = set()
    try:
        with (base / "opportunities.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (
                    record.get("origin") == "REAL"
                    and record.get("feature_schema_version") == V1_FEATURE_SCHEMA_VERSION
                    and record.get("session_id")
                ):
                    session = str(record["session_id"])
                    sessions.add(session)
                    snapshots.append(
                        FeatureSnapshot(
                            datetime.fromisoformat(str(record["timestamp_utc"])),
                            V1_FEATURE_SCHEMA_VERSION,
                            {
                                str(name): float(value)
                                for name, value in record.get("features", {}).items()
                            },
                        )
                    )
        labels: list[OpportunityLabel] = []
        with (base / "labels.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("origin") == "REAL" and str(record.get("session_id")) in sessions:
                    labels.append(_experience_label(record))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ConfidenceDatasetError(f"could not read REAL V1 experience from {base}") from exc
    return snapshots, labels, sessions


# Kept for IV2-4's existing read-only qualification script.
_read_real_v1_experience = read_real_v1_experience


def _experience_label(record: Mapping[str, Any]) -> OpportunityLabel:
    outcome_timestamp = record.get("outcome_timestamp_utc")
    return OpportunityLabel(
        str(record.get("label_schema_version", "labels-v0")),
        datetime.fromisoformat(str(record["timestamp_utc"])),
        LabelSide(str(record["side"])),
        float(record["entry_price"]),
        float(record["target_price"]),
        float(record["stop_price"]),
        LabelOutcome(str(record["outcome"])),
        datetime.fromisoformat(str(outcome_timestamp)) if outcome_timestamp else None,
        float(record["time_to_outcome_seconds"])
        if record.get("time_to_outcome_seconds") is not None
        else None,
        record.get("source_sequence"),
        record.get("symbol_context"),
        str(record["session_id"]),
    )
