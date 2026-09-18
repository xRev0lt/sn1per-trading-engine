"""Deterministic side-specific supervised datasets and temporal splits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Mapping

import numpy as np

from ..domain import FeatureSnapshot
from ..features.schema import FEATURE_SCHEMA_VERSION, feature_schema
from ..labels.contracts import LabelOutcome, LabelSide, OpportunityLabel

DATASET_SCHEMA_VERSION = "dataset-v0"


class DatasetError(ValueError):
    """Raised when feature/label records cannot form a safe dataset."""


@dataclass(frozen=True, slots=True)
class BinaryDataset:
    side: LabelSide
    feature_names: tuple[str, ...]
    features: np.ndarray
    targets: np.ndarray
    timestamps_utc: tuple[datetime, ...]
    session_ids: tuple[str, ...]
    source_sequences: tuple[int | None, ...]
    origins: tuple[str, ...] = ()
    feature_schema_version: str = FEATURE_SCHEMA_VERSION

    @property
    def sample_count(self) -> int:
        return int(self.targets.shape[0])

    @property
    def class_counts(self) -> dict[int, int]:
        return {value: int(np.sum(self.targets == value)) for value in (0, 1)}

    @property
    def training_schema(self) -> tuple[str, ...]:
        return ("session_id", "timestamp_utc", "side", *self.feature_names, "target")


@dataclass(frozen=True, slots=True)
class DatasetBuildResult:
    datasets: dict[LabelSide, BinaryDataset]
    excluded_outcome_counts: dict[LabelOutcome, int]
    skipped_missing_feature_count: int
    skipped_missing_snapshot_count: int
    deduplicated_timestamp_count: int = 0

    @property
    def long(self) -> BinaryDataset:
        return self.datasets[LabelSide.LONG]

    @property
    def short(self) -> BinaryDataset:
        return self.datasets[LabelSide.SHORT]


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    train: BinaryDataset
    validation: BinaryDataset
    test: BinaryDataset


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        raise DatasetError("timestamps must be timezone-aware")
    return timestamp.astimezone(timezone.utc)


def build_datasets(
    snapshots: Iterable[FeatureSnapshot],
    labels: Iterable[OpportunityLabel],
    *,
    origin_by_session: Mapping[str, str] | None = None,
    feature_schema_version: str = FEATURE_SCHEMA_VERSION,
) -> DatasetBuildResult:
    """Join snapshots to labels by timestamp and side, excluding non-supervised outcomes."""
    schema = feature_schema(feature_schema_version)
    snapshot_by_timestamp: dict[datetime, FeatureSnapshot] = {}
    duplicate_snapshot_count = 0
    for snapshot in snapshots:
        timestamp = _utc(snapshot.timestamp_utc)
        if timestamp in snapshot_by_timestamp:
            duplicate_snapshot_count += 1
            continue
        snapshot_by_timestamp[timestamp] = snapshot

    rows: dict[LabelSide, list[tuple[datetime, str, int | None, list[float], int]]] = {
        LabelSide.LONG: [],
        LabelSide.SHORT: [],
    }
    excluded = {outcome: 0 for outcome in LabelOutcome}
    missing_features = 0
    missing_snapshots = 0
    duplicate_label_count = 0
    seen: set[tuple[LabelSide, datetime, str]] = set()
    for label in labels:
        if label.outcome not in (LabelOutcome.TP, LabelOutcome.SL):
            excluded[label.outcome] += 1
            continue
        timestamp = _utc(label.timestamp_utc)
        snapshot = snapshot_by_timestamp.get(timestamp)
        if snapshot is None:
            missing_snapshots += 1
            continue
        if snapshot.feature_schema_version != schema.version:
            raise DatasetError("feature schema is incompatible with dataset schema")
        if any(
            name not in snapshot.numeric_features
            or not math.isfinite(float(snapshot.numeric_features[name]))
            for name in schema.names
        ):
            missing_features += 1
            continue
        session_id = label.session_id or "unknown-session"
        key = (label.side, timestamp, session_id)
        if key in seen:
            duplicate_label_count += 1
            continue
        seen.add(key)
        rows[label.side].append(
            (
                timestamp,
                session_id,
                label.source_sequence,
                    [float(snapshot.numeric_features[name]) for name in schema.names],
                1 if label.outcome is LabelOutcome.TP else 0,
            )
        )

    datasets: dict[LabelSide, BinaryDataset] = {}
    for side in (LabelSide.LONG, LabelSide.SHORT):
        ordered = sorted(rows[side], key=lambda row: (row[0], row[2] is None, row[2] or -1))
        datasets[side] = BinaryDataset(
            side=side,
            feature_names=schema.names,
            features=np.asarray([row[3] for row in ordered], dtype=np.float64).reshape(
                (-1, len(schema.names))
            ),
            targets=np.asarray([row[4] for row in ordered], dtype=np.int64),
            timestamps_utc=tuple(row[0] for row in ordered),
            session_ids=tuple(row[1] for row in ordered),
            source_sequences=tuple(row[2] for row in ordered),
            origins=tuple(
                (origin_by_session or {}).get(row[1], "HISTORICAL") for row in ordered
            ),
            feature_schema_version=schema.version,
        )
    return DatasetBuildResult(
        datasets=datasets,
        excluded_outcome_counts=excluded,
        skipped_missing_feature_count=missing_features,
        skipped_missing_snapshot_count=missing_snapshots,
        deduplicated_timestamp_count=duplicate_snapshot_count + duplicate_label_count,
    )


def split_temporal(
    dataset: BinaryDataset, train_fraction: float = 0.6, validation_fraction: float = 0.2
) -> TemporalSplit:
    """Split chronologically without shuffling or overlapping examples."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise DatasetError("split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise DatasetError("train and validation fractions must leave a test partition")
    count = dataset.sample_count
    if count < 3:
        raise DatasetError("at least three samples are required for temporal splitting")
    train_count = max(1, int(count * train_fraction))
    validation_count = max(1, int(count * validation_fraction))
    if train_count + validation_count >= count:
        validation_count = count - train_count - 1
    if validation_count < 1:
        train_count = count - 2
        validation_count = 1

    def subset(start: int, end: int) -> BinaryDataset:
        return BinaryDataset(
            side=dataset.side,
            feature_names=dataset.feature_names,
            features=dataset.features[start:end],
            targets=dataset.targets[start:end],
            timestamps_utc=dataset.timestamps_utc[start:end],
            session_ids=dataset.session_ids[start:end],
            source_sequences=dataset.source_sequences[start:end],
            origins=dataset.origins[start:end],
            feature_schema_version=dataset.feature_schema_version,
        )

    return TemporalSplit(
        train=subset(0, train_count),
        validation=subset(train_count, train_count + validation_count),
        test=subset(train_count + validation_count, count),
    )
