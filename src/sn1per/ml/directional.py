"""Candidate-only Intelligence V2 Directional Core.

This module intentionally does not connect the new core to LIVE, REPLAY,
Strategy, execution, or the existing ACTIVE model.  It trains and serves a
direction-only candidate behind the V2 contracts.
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
    V1_DIRECTIONAL_FEATURE_NAMES,
    DirectionalFeatureSet,
    DirectionalPrediction,
    DirectionalSide,
    ExplanationChannel,
    ExplanationFeatureGroup,
    FeatureDriver,
    FeatureSnapshot,
)
from ..features.schema import V1_FEATURE_SCHEMA_VERSION
from ..labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from .dataset import BinaryDataset, TemporalSplit
from .predictor import PredictorLoadError, XGBoostPredictor, train_baseline

DIRECTIONAL_CORE_SCHEMA_VERSION = "directional-core-v1"
DIRECTIONAL_DATASET_SCHEMA_VERSION = "directional-dataset-v1"
DEFAULT_DIRECTIONAL_EDGE_THRESHOLD = 0.10


class DirectionalCoreError(ValueError):
    """Raised when a directional candidate cannot be built or served safely."""


class DirectionalDatasetError(DirectionalCoreError):
    """Raised when REAL directional samples cannot form a safe dataset."""


@dataclass(frozen=True, slots=True)
class DirectionalDatasetBuildResult:
    datasets: dict[LabelSide, BinaryDataset]
    real_session_ids: tuple[str, ...]
    excluded_non_real_count: int
    excluded_non_real_by_origin: dict[str, int]
    skipped_missing_feature_count: int
    skipped_missing_snapshot_count: int

    @property
    def long(self) -> BinaryDataset:
        return self.datasets[LabelSide.LONG]

    @property
    def short(self) -> BinaryDataset:
        return self.datasets[LabelSide.SHORT]


@dataclass(frozen=True, slots=True)
class DirectionalTrainingResult:
    model: "DirectionalCoreModel"
    datasets: DirectionalDatasetBuildResult
    splits: dict[LabelSide, TemporalSplit]
    report: dict[str, Any]


def build_directional_datasets(
    snapshots: Iterable[FeatureSnapshot],
    labels: Iterable[OpportunityLabel],
    *,
    origin_by_session: Mapping[str, str],
) -> DirectionalDatasetBuildResult:
    """Build independent side datasets from finalized REAL labels only."""
    if not origin_by_session:
        raise DirectionalDatasetError("explicit session origins are required")
    snapshot_by_timestamp: dict[datetime, FeatureSnapshot] = {}
    duplicate_snapshots = 0
    for snapshot in snapshots:
        timestamp = _utc(snapshot.timestamp_utc)
        if timestamp in snapshot_by_timestamp:
            duplicate_snapshots += 1
            continue
        snapshot_by_timestamp[timestamp] = snapshot

    rows: dict[LabelSide, list[tuple[datetime, str, int | None, list[float], int]]] = {
        LabelSide.LONG: [],
        LabelSide.SHORT: [],
    }
    excluded_by_origin: dict[str, int] = {}
    missing_features = 0
    missing_snapshots = 0
    seen: set[tuple[LabelSide, datetime, str]] = set()
    for label in labels:
        session_id = label.session_id
        origin = origin_by_session.get(session_id or "", "UNKNOWN")
        if origin != "REAL":
            excluded_by_origin[origin] = excluded_by_origin.get(origin, 0) + 1
            continue
        if label.outcome not in (LabelOutcome.TP, LabelOutcome.SL):
            continue
        timestamp = _utc(label.timestamp_utc)
        snapshot = snapshot_by_timestamp.get(timestamp)
        if snapshot is None:
            missing_snapshots += 1
            continue
        if snapshot.feature_schema_version != V1_FEATURE_SCHEMA_VERSION:
            raise DirectionalDatasetError("directional core requires features-v1 snapshots")
        if any(
            name not in snapshot.numeric_features
            or not math.isfinite(float(snapshot.numeric_features[name]))
            for name in V1_DIRECTIONAL_FEATURE_NAMES
        ):
            missing_features += 1
            continue
        if session_id is None:
            raise DirectionalDatasetError("REAL labels require a session_id")
        key = (label.side, timestamp, session_id)
        if key in seen:
            continue
        seen.add(key)
        rows[label.side].append(
            (
                timestamp,
                session_id,
                label.source_sequence,
                [float(snapshot.numeric_features[name]) for name in V1_DIRECTIONAL_FEATURE_NAMES],
                1 if label.outcome is LabelOutcome.TP else 0,
            )
        )

    datasets: dict[LabelSide, BinaryDataset] = {}
    for side in (LabelSide.LONG, LabelSide.SHORT):
        ordered = sorted(rows[side], key=lambda row: (row[0], row[1], row[2] is None, row[2] or -1))
        datasets[side] = BinaryDataset(
            side=side,
            feature_names=V1_DIRECTIONAL_FEATURE_NAMES,
            features=np.asarray([row[3] for row in ordered], dtype=np.float64).reshape(
                (-1, len(V1_DIRECTIONAL_FEATURE_NAMES))
            ),
            targets=np.asarray([row[4] for row in ordered], dtype=np.int64),
            timestamps_utc=tuple(row[0] for row in ordered),
            session_ids=tuple(row[1] for row in ordered),
            source_sequences=tuple(row[2] for row in ordered),
            origins=tuple("REAL" for _ in ordered),
            feature_schema_version=V1_FEATURE_SCHEMA_VERSION,
        )
    return DirectionalDatasetBuildResult(
        datasets=datasets,
        real_session_ids=tuple(
            sorted({session for dataset in datasets.values() for session in dataset.session_ids})
        ),
        excluded_non_real_count=sum(excluded_by_origin.values()),
        excluded_non_real_by_origin=dict(sorted(excluded_by_origin.items())),
        skipped_missing_feature_count=missing_features,
        skipped_missing_snapshot_count=missing_snapshots + duplicate_snapshots,
    )


def build_real_directional_dataset_from_experience(
    root: str | Path = "data",
) -> DirectionalDatasetBuildResult:
    """Read compatible REAL experience streams without loading non-V1 history."""
    base = Path(root) / "experience"
    snapshots: list[FeatureSnapshot] = []
    real_v1_sessions: set[str] = set()
    opportunities_path = base / "opportunities.jsonl"
    try:
        with opportunities_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (
                    record.get("origin") == "REAL"
                    and record.get("feature_schema_version") == V1_FEATURE_SCHEMA_VERSION
                    and record.get("session_id")
                ):
                    session_id = str(record["session_id"])
                    real_v1_sessions.add(session_id)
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
                if (
                    record.get("origin") == "REAL"
                    and str(record.get("session_id")) in real_v1_sessions
                ):
                    labels.append(_experience_label(record))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise DirectionalDatasetError(
            f"could not read REAL directional experience from {base}"
        ) from exc
    return build_directional_datasets(
        snapshots,
        labels,
        origin_by_session={session: "REAL" for session in sorted(real_v1_sessions)},
    )


def merge_directional_dataset_results(
    results: Iterable[DirectionalDatasetBuildResult],
) -> DirectionalDatasetBuildResult:
    """Merge sessions without duplicating a session or changing row chronology."""
    items = tuple(results)
    if not items:
        raise DirectionalDatasetError("at least one REAL dataset result is required")
    merged: dict[LabelSide, BinaryDataset] = {}
    for side in (LabelSide.LONG, LabelSide.SHORT):
        rows = []
        seen: set[tuple[str, datetime, int | None]] = set()
        for result in items:
            dataset = result.datasets[side]
            if dataset.feature_names != V1_DIRECTIONAL_FEATURE_NAMES:
                raise DirectionalDatasetError("directional feature schemas do not match")
            for timestamp, session, sequence, features, target, origin in zip(
                dataset.timestamps_utc,
                dataset.session_ids,
                dataset.source_sequences,
                dataset.features,
                dataset.targets,
                dataset.origins,
                strict=True,
            ):
                key = (session, timestamp, sequence)
                if key not in seen:
                    seen.add(key)
                    rows.append((timestamp, session, sequence, features, target, origin))
        rows.sort(key=lambda row: (row[0], row[1], row[2] is None, row[2] or -1))
        merged[side] = BinaryDataset(
            side=side,
            feature_names=V1_DIRECTIONAL_FEATURE_NAMES,
            features=np.asarray([row[3] for row in rows], dtype=np.float64).reshape(
                (-1, len(V1_DIRECTIONAL_FEATURE_NAMES))
            ),
            targets=np.asarray([row[4] for row in rows], dtype=np.int64),
            timestamps_utc=tuple(row[0] for row in rows),
            session_ids=tuple(row[1] for row in rows),
            source_sequences=tuple(row[2] for row in rows),
            origins=tuple(row[5] for row in rows),
            feature_schema_version=V1_FEATURE_SCHEMA_VERSION,
        )
    return DirectionalDatasetBuildResult(
        datasets=merged,
        real_session_ids=tuple(
            sorted({session for dataset in merged.values() for session in dataset.session_ids})
        ),
        excluded_non_real_count=sum(item.excluded_non_real_count for item in items),
        excluded_non_real_by_origin=_sum_origin_counts(items),
        skipped_missing_feature_count=sum(item.skipped_missing_feature_count for item in items),
        skipped_missing_snapshot_count=sum(item.skipped_missing_snapshot_count for item in items),
    )


def split_directional_sessions(
    dataset: BinaryDataset,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> TemporalSplit:
    """Split complete sessions chronologically; no session crosses a partition."""
    if dataset.feature_names != V1_DIRECTIONAL_FEATURE_NAMES:
        raise DirectionalDatasetError("dataset is not a directional feature dataset")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise DirectionalDatasetError("split fractions must be between zero and one")
    sessions: dict[str, datetime] = {}
    for timestamp, session in zip(dataset.timestamps_utc, dataset.session_ids, strict=True):
        sessions[session] = min(sessions.get(session, timestamp), timestamp)
    ordered_sessions = [
        session for session, _ in sorted(sessions.items(), key=lambda item: (item[1], item[0]))
    ]
    if len(ordered_sessions) < 3:
        raise DirectionalDatasetError("at least three sessions are required for validation")
    train_count = max(1, int(len(ordered_sessions) * train_fraction))
    validation_count = max(1, int(len(ordered_sessions) * validation_fraction))
    if train_count + validation_count >= len(ordered_sessions):
        validation_count = len(ordered_sessions) - train_count - 1
    if validation_count < 1:
        train_count = len(ordered_sessions) - 2
        validation_count = 1
    train_sessions = frozenset(ordered_sessions[:train_count])
    validation_sessions = frozenset(
        ordered_sessions[train_count : train_count + validation_count]
    )
    test_sessions = frozenset(ordered_sessions[train_count + validation_count :])

    def subset(allowed: frozenset[str]) -> BinaryDataset:
        indexes = [index for index, session in enumerate(dataset.session_ids) if session in allowed]
        return BinaryDataset(
            side=dataset.side,
            feature_names=dataset.feature_names,
            features=dataset.features[indexes],
            targets=dataset.targets[indexes],
            timestamps_utc=tuple(dataset.timestamps_utc[index] for index in indexes),
            session_ids=tuple(dataset.session_ids[index] for index in indexes),
            source_sequences=tuple(dataset.source_sequences[index] for index in indexes),
            origins=tuple(dataset.origins[index] for index in indexes),
            feature_schema_version=dataset.feature_schema_version,
        )

    split = TemporalSplit(
        subset(train_sessions), subset(validation_sessions), subset(test_sessions)
    )
    if (
        not split.train.sample_count
        or not split.validation.sample_count
        or not split.test.sample_count
    ):
        raise DirectionalDatasetError("session split produced an empty partition")
    if split.train.timestamps_utc[-1] > split.validation.timestamps_utc[0]:
        raise DirectionalDatasetError("session validation is not chronological")
    if split.validation.timestamps_utc[-1] > split.test.timestamps_utc[0]:
        raise DirectionalDatasetError("session test is not chronological")
    return split


@dataclass(slots=True)
class DirectionalCoreModel:
    """Two independent directional classifiers behind the V2 core contract."""

    model_id: str
    long: XGBoostPredictor
    short: XGBoostPredictor
    feature_names: tuple[str, ...] = V1_DIRECTIONAL_FEATURE_NAMES
    feature_schema_version: str = V1_FEATURE_SCHEMA_VERSION
    model_version: str | None = None
    model_maturity: str = "CANDIDATE"
    directional_edge_threshold: float = DEFAULT_DIRECTIONAL_EDGE_THRESHOLD

    def __post_init__(self) -> None:
        if not self.model_id:
            raise DirectionalCoreError("directional model_id must not be empty")
        if self.feature_names != V1_DIRECTIONAL_FEATURE_NAMES:
            raise DirectionalCoreError("directional model feature names are not the V2 list")
        if self.feature_schema_version != V1_FEATURE_SCHEMA_VERSION:
            raise DirectionalCoreError("directional core requires features-v1")
        if (
            self.long.feature_names != self.feature_names
            or self.short.feature_names != self.feature_names
        ):
            raise DirectionalCoreError("directional model sides must share the directional schema")
        if not 0 < self.directional_edge_threshold <= 1:
            raise DirectionalCoreError("directional edge threshold must be positive and bounded")
        if self.model_version is None:
            self.model_version = self.model_id

    def _vector(self, features: DirectionalFeatureSet) -> np.ndarray:
        if not isinstance(features, DirectionalFeatureSet):
            raise TypeError("Directional Core requires DirectionalFeatureSet")
        if features.feature_schema_version != self.feature_schema_version:
            raise DirectionalCoreError("directional feature schema does not match the model")
        try:
            vector = np.asarray(
                [[float(features.features[name]) for name in self.feature_names]], dtype=np.float64
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DirectionalCoreError("directional features are incomplete") from exc
        if not np.isfinite(vector).all():
            raise DirectionalCoreError("directional features must be finite")
        return vector

    def _probabilities(self, features: DirectionalFeatureSet) -> tuple[float, float]:
        vector = self._vector(features)
        p_long = float(self.long.predict_probability(vector)[0])
        p_short = float(self.short.predict_probability(vector)[0])
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in (p_long, p_short)):
            raise DirectionalCoreError("directional model probabilities are invalid")
        return p_long, p_short

    def predict(self, features: DirectionalFeatureSet) -> DirectionalPrediction:
        """Produce direction from directional features only; no context is accepted."""
        p_long, p_short = self._probabilities(features)
        edge = p_long - p_short
        direction = self.direction_for(edge)
        drivers = _drivers(self, features, direction)
        if direction is not DirectionalSide.UNCERTAIN and not drivers:
            direction = DirectionalSide.UNCERTAIN
        return DirectionalPrediction(
            prediction_id=features.prediction_id,
            timestamp_utc=features.timestamp_utc,
            p_long_core=p_long,
            p_short_core=p_short,
            directional_edge=edge,
            direction=direction,
            directional_strength=abs(edge) if direction is not DirectionalSide.UNCERTAIN else 0.0,
            directional_drivers=drivers,
            model_id=self.model_id,
            feature_schema_version=self.feature_schema_version,
            model_version=self.model_version,
        )

    def direction_for(self, edge: float) -> DirectionalSide:
        if not math.isfinite(edge):
            raise DirectionalCoreError("directional edge must be finite")
        if edge >= self.directional_edge_threshold:
            return DirectionalSide.LONG
        if edge <= -self.directional_edge_threshold:
            return DirectionalSide.SHORT
        return DirectionalSide.UNCERTAIN

    def explain(
        self,
        features: DirectionalFeatureSet,
        prediction: DirectionalPrediction | None = None,
        *,
        top_n: int = 5,
    ) -> tuple[ExplanationChannel | None, ExplanationChannel | None]:
        """Return local explanations for both sides using only directional features."""
        if prediction is None:
            prediction = self.predict(features)
        if prediction.prediction_id != features.prediction_id:
            raise DirectionalCoreError("explanation prediction and feature ids must match")
        vector = self._vector(features)
        channels = (
            self.long.explain(vector, reported_probability=prediction.p_long_core, top_n=top_n),
            self.short.explain(vector, reported_probability=prediction.p_short_core, top_n=top_n),
        )
        return tuple(_directional_channel(channel) for channel in channels)  # type: ignore[return-value]

    def model_size_bytes(self) -> int:
        return sum(
            len(model.estimator.get_booster().save_raw())
            for model in (self.long, self.short)
        )

    def save(self, path: str | Path) -> Path:
        """Persist an immutable candidate bundle without touching ACTIVE pointers."""
        destination = Path(path)
        if destination.exists():
            raise DirectionalCoreError(f"directional candidate already exists: {destination}")
        destination.mkdir(parents=True)
        try:
            self.long.estimator.save_model(destination / "long.ubj")
            self.short.estimator.save_model(destination / "short.ubj")
            metadata = {
                "directional_core_schema_version": DIRECTIONAL_CORE_SCHEMA_VERSION,
                "model_id": self.model_id,
                "model_version": self.model_version,
                "model_maturity": self.model_maturity,
                "feature_schema_version": self.feature_schema_version,
                "feature_names": list(self.feature_names),
                "directional_edge_threshold": self.directional_edge_threshold,
                "sides": ["LONG", "SHORT"],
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


def load_directional_core(path: str | Path) -> DirectionalCoreModel:
    """Load a V2 candidate bundle without consulting or mutating ACTIVE."""
    bundle = Path(path)
    try:
        metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        if metadata["directional_core_schema_version"] != DIRECTIONAL_CORE_SCHEMA_VERSION:
            raise DirectionalCoreError("unsupported directional core bundle schema")
        feature_names = tuple(str(name) for name in metadata["feature_names"])
        if feature_names != V1_DIRECTIONAL_FEATURE_NAMES:
            raise DirectionalCoreError("directional bundle feature names are incompatible")
        if metadata["feature_schema_version"] != V1_FEATURE_SCHEMA_VERSION:
            raise DirectionalCoreError("directional bundle feature schema is incompatible")
        from xgboost import XGBClassifier

        long_estimator = XGBClassifier(n_jobs=1)
        short_estimator = XGBClassifier(n_jobs=1)
        long_estimator.load_model(bundle / "long.ubj")
        short_estimator.load_model(bundle / "short.ubj")
        return DirectionalCoreModel(
            model_id=str(metadata["model_id"]),
            long=XGBoostPredictor(LabelSide.LONG, feature_names, long_estimator),
            short=XGBoostPredictor(LabelSide.SHORT, feature_names, short_estimator),
            feature_names=feature_names,
            feature_schema_version=str(metadata["feature_schema_version"]),
            model_version=str(metadata.get("model_version") or metadata["model_id"]),
            model_maturity=str(metadata.get("model_maturity", "CANDIDATE")),
            directional_edge_threshold=float(metadata["directional_edge_threshold"]),
        )
    except DirectionalCoreError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, ImportError) as exc:
        raise PredictorLoadError(f"could not load directional core bundle: {bundle}") from exc


def train_directional_core(
    datasets: DirectionalDatasetBuildResult,
    *,
    model_id: str,
    seed: int = 7,
    directional_edge_threshold: float = DEFAULT_DIRECTIONAL_EDGE_THRESHOLD,
) -> DirectionalTrainingResult:
    """Train independent LONG/SHORT candidates on REAL-only session splits."""
    if any(
        origin != "REAL" for dataset in datasets.datasets.values() for origin in dataset.origins
    ):
        raise DirectionalDatasetError("directional core training accepts REAL samples only")
    splits = {
        side: split_directional_sessions(datasets.datasets[side])
        for side in (LabelSide.LONG, LabelSide.SHORT)
    }
    trained = {
        side: train_baseline(datasets.datasets[side], splits[side], seed=seed)
        for side in (LabelSide.LONG, LabelSide.SHORT)
    }
    model = DirectionalCoreModel(
        model_id=model_id,
        long=trained[LabelSide.LONG].predictor,
        short=trained[LabelSide.SHORT].predictor,
        directional_edge_threshold=directional_edge_threshold,
    )
    report = _training_report(model, datasets, splits, trained)
    return DirectionalTrainingResult(model, datasets, splits, report)


def _training_report(
    model: DirectionalCoreModel,
    datasets: DirectionalDatasetBuildResult,
    splits: dict[LabelSide, TemporalSplit],
    trained: Mapping[LabelSide, Any],
) -> dict[str, Any]:
    validation = _directional_distribution(model, splits[LabelSide.LONG].validation)
    test = _directional_distribution(model, splits[LabelSide.LONG].test)
    return {
        "report_schema_version": DIRECTIONAL_CORE_SCHEMA_VERSION,
        "candidate_model_id": model.model_id,
        "feature_schema_version": model.feature_schema_version,
        "directional_feature_names": list(model.feature_names),
        "directional_edge_threshold": model.directional_edge_threshold,
        "dataset_session_coverage": {
            "real_session_count": len(datasets.real_session_ids),
            "real_session_ids": list(datasets.real_session_ids),
            "long_examples": datasets.long.sample_count,
            "short_examples": datasets.short.sample_count,
            "excluded_non_real_count": datasets.excluded_non_real_count,
            "excluded_non_real_by_origin": datasets.excluded_non_real_by_origin,
            "skipped_missing_feature_count": datasets.skipped_missing_feature_count,
            "skipped_missing_snapshot_count": datasets.skipped_missing_snapshot_count,
        },
        "metrics": {
            side.value: {
                partition: _metric_summary(metrics)
                for partition, metrics in trained[side].metrics.items()
            }
            for side in (LabelSide.LONG, LabelSide.SHORT)
        },
        "distribution": {"validation": validation, "test": test},
        "session_aware_validation": {
            side.value: {
                "train_sessions": sorted(set(splits[side].train.session_ids)),
                "validation_sessions": sorted(set(splits[side].validation.session_ids)),
                "test_sessions": sorted(set(splits[side].test.session_ids)),
                "overlap": _split_overlap(splits[side]),
            }
            for side in (LabelSide.LONG, LabelSide.SHORT)
        },
        "directional_group_usage": {
            side.value: _group_usage(model_side)
            for side, model_side in (
                (LabelSide.LONG, model.long),
                (LabelSide.SHORT, model.short),
            )
        },
        "performance": _performance_report(model, splits[LabelSide.LONG].test),
        "validation_gates": {
            "real_only": all(
                origin == "REAL"
                for dataset in datasets.datasets.values()
                for origin in dataset.origins
            ),
            "session_overlap": any(
                _split_overlap(splits[side]) for side in (LabelSide.LONG, LabelSide.SHORT)
            ),
            "pathological_one_sided_collapse": _pathological_collapse(validation),
        },
    }


def _directional_distribution(
    model: DirectionalCoreModel, dataset: BinaryDataset
) -> dict[str, Any]:
    if not dataset.sample_count:
        return {
            "sample_count": 0,
            "p_long_core": {},
            "p_short_core": {},
            "directional_edge": {},
            "rates": {},
        }
    p_long = model.long.predict_probability(dataset.features)
    p_short = model.short.predict_probability(dataset.features)
    edges = p_long - p_short
    directions = [model.direction_for(float(edge)) for edge in edges]
    counts = {side.value: directions.count(side) for side in DirectionalSide}
    total = len(directions)
    return {
        "sample_count": total,
        "p_long_core": _distribution(p_long),
        "p_short_core": _distribution(p_short),
        "directional_edge": _distribution(edges),
        "rates": {side: count / total for side, count in counts.items()},
        "counts": counts,
        "per_session_directional_balance": _per_session_balance(
            dataset, p_long, p_short, model
        ),
    }


def _per_session_balance(
    dataset: BinaryDataset,
    p_long: np.ndarray,
    p_short: np.ndarray,
    model: DirectionalCoreModel,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for session in sorted(set(dataset.session_ids)):
        indexes = [index for index, value in enumerate(dataset.session_ids) if value == session]
        sides = [model.direction_for(float(p_long[index] - p_short[index])) for index in indexes]
        output[session] = {
            "sample_count": len(indexes),
            "counts": {side.value: sides.count(side) for side in DirectionalSide},
            "rates": {
                side.value: sides.count(side) / len(sides) for side in DirectionalSide
            },
        }
    return output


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


def _metric_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    calibration = metrics.get("calibration", {})
    return {
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
        "brier": metrics.get("brier_score"),
        "calibration_gap": calibration.get("absolute_rate_gap"),
        "sample_count": metrics.get("sample_count"),
    }


def _group_usage(model: XGBoostPredictor) -> dict[str, Any]:
    groups = {
        ExplanationFeatureGroup.TREND.value: [],
        ExplanationFeatureGroup.MOMENTUM.value: [],
        ExplanationFeatureGroup.VWAP.value: [],
        ExplanationFeatureGroup.DIRECTIONAL_PRICE_STRUCTURE.value: [],
    }
    gain = _importance(model, "gain")
    split_count = _importance(model, "weight")
    total_gain = sum(gain.values())
    for feature in V1_DIRECTIONAL_FEATURE_NAMES:
        group = _directional_group(feature).value
        groups[group].append(
            {
                "feature": feature,
                "used": bool(split_count.get(feature, 0) or gain.get(feature, 0.0)),
                "split_count": int(split_count.get(feature, 0)),
                "aggregate_gain": float(gain.get(feature, 0.0)),
                "contribution_share": float(gain.get(feature, 0.0) / total_gain)
                if total_gain
                else 0.0,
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
    output: dict[str, float] = {}
    for key, value in raw.items():
        if key in model.feature_names:
            name = key
        elif key.startswith("f") and key[1:].isdigit() and int(key[1:]) < len(model.feature_names):
            name = model.feature_names[int(key[1:])]
        else:
            continue
        output[name] = float(value)
    return output


def _drivers(
    model: DirectionalCoreModel, features: DirectionalFeatureSet, direction: DirectionalSide
) -> tuple[FeatureDriver, ...]:
    predictor = model.long if direction is DirectionalSide.LONG else model.short
    importance = _importance(predictor, "gain")
    names = [
        name
        for name, _ in sorted(importance.items(), key=lambda item: (-item[1], item[0]))
        if name in features.features
    ][:5]
    return tuple(FeatureDriver(name, float(features.features[name])) for name in names)


def _directional_channel(channel: ExplanationChannel) -> ExplanationChannel:
    def rewrite(item):
        return replace(item, semantic_group=_directional_group(item.feature_name))

    return replace(
        channel,
        contributions=tuple(rewrite(item) for item in channel.contributions),
        top_positive_drivers=tuple(rewrite(item) for item in channel.top_positive_drivers),
        top_negative_drivers=tuple(rewrite(item) for item in channel.top_negative_drivers),
    )


def _directional_group(name: str) -> ExplanationFeatureGroup:
    if name in {"return_1", "return_5", "momentum_5_norm", "price_velocity_1_norm"}:
        return ExplanationFeatureGroup.MOMENTUM
    if name in {"price_to_vwap_norm", "vwap_slope_norm"}:
        return ExplanationFeatureGroup.VWAP
    if name in {"distance_to_recent_high_10_norm", "distance_to_recent_low_10_norm", "hh_hl_lh_ll"}:
        return ExplanationFeatureGroup.DIRECTIONAL_PRICE_STRUCTURE
    return ExplanationFeatureGroup.TREND


def _split_overlap(split: TemporalSplit) -> bool:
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


def _pathological_collapse(distribution: Mapping[str, Any]) -> bool:
    counts = distribution.get("counts", {})
    non_uncertain = counts.get("LONG", 0) + counts.get("SHORT", 0)
    return bool(non_uncertain >= 20 and (counts.get("LONG", 0) == 0 or counts.get("SHORT", 0) == 0))


def _performance_report(model: DirectionalCoreModel, dataset: BinaryDataset) -> dict[str, Any]:
    if not dataset.sample_count:
        return {"inference_latency_ms": {}, "explanation_latency_ms": {}, "model_size_bytes": None}
    count = min(dataset.sample_count, 32)
    views = tuple(
        DirectionalFeatureSet(
            dataset.timestamps_utc[index],
            f"benchmark-{index}",
            dict(zip(model.feature_names, dataset.features[index], strict=True)),
        )
        for index in range(count)
    )
    inference: list[float] = []
    explanations: list[float] = []
    predictions = []
    for view in views:
        started = perf_counter_ns()
        prediction = model.predict(view)
        inference.append((perf_counter_ns() - started) / 1_000_000)
        predictions.append((view, prediction))
    for view, prediction in predictions[: min(8, len(predictions))]:
        started = perf_counter_ns()
        model.explain(view, prediction)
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


def _sum_origin_counts(results: tuple[DirectionalDatasetBuildResult, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        for origin, count in result.excluded_non_real_by_origin.items():
            counts[origin] = counts.get(origin, 0) + count
    return dict(sorted(counts.items()))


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
        (
            float(record["time_to_outcome_seconds"])
            if record.get("time_to_outcome_seconds") is not None
            else None
        ),
        record.get("source_sequence"),
        record.get("symbol_context"),
        str(record["session_id"]),
    )


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        raise DirectionalDatasetError("timestamps must be timezone-aware")
    return timestamp.astimezone(timezone.utc)
