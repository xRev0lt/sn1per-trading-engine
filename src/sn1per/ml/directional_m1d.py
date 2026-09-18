"""Candidate-only M1D training over the M1A→M1B→M1C directional pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ..domain import V1_DIRECTIONAL_FEATURE_NAMES
from ..labels.contracts import LabelSide
from .directional import (
    DEFAULT_DIRECTIONAL_EDGE_THRESHOLD,
    DirectionalCoreModel,
    _group_usage,
    _latency_percentiles,
)
from .directional_target import DirectionalTargetState, DirectionalTargetView
from .predictor import BASELINE_XGBOOST_PARAMETERS, XGBoostPredictor

M1D_TRAINING_SCHEMA_VERSION = "iv2-directional-m1d-v1"


class M1DTrainingError(ValueError):
    """Raised when resolved M1C targets cannot form a chronological candidate."""


@dataclass(frozen=True, slots=True)
class M1DDataset:
    features: np.ndarray
    long_targets: np.ndarray
    short_targets: np.ndarray
    weights: np.ndarray
    timestamps_utc: tuple[datetime, ...]
    session_ids: tuple[str, ...]
    source_ids: tuple[str, ...]

    @property
    def sample_count(self) -> int:
        return len(self.timestamps_utc)

    @property
    def weighted_mass(self) -> float:
        return float(np.sum(self.weights))

    def subset(self, sessions: frozenset[str]) -> "M1DDataset":
        indexes = [index for index, session in enumerate(self.session_ids) if session in sessions]
        return M1DDataset(
            self.features[indexes],
            self.long_targets[indexes],
            self.short_targets[indexes],
            self.weights[indexes],
            tuple(self.timestamps_utc[index] for index in indexes),
            tuple(self.session_ids[index] for index in indexes),
            tuple(self.source_ids[index] for index in indexes),
        )


@dataclass(frozen=True, slots=True)
class M1DSplit:
    train: M1DDataset
    validation: M1DDataset
    test: M1DDataset
    unresolved_only_sessions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class M1DTrainingResult:
    model: DirectionalCoreModel
    dataset: M1DDataset
    split: M1DSplit
    report: dict[str, Any]


def build_m1d_dataset(target_view: DirectionalTargetView) -> M1DDataset:
    """Use resolved M1C targets, M1B weights, and only the 20 directional features."""
    rows = [
        row for row in target_view.rows if row.target_state is not DirectionalTargetState.UNRESOLVED
    ]
    if not rows:
        raise M1DTrainingError("M1C contains no resolved targets")
    return M1DDataset(
        np.asarray(
            [
                [
                    row.weighted_anchor.anchor.directional_features.features[name]
                    for name in V1_DIRECTIONAL_FEATURE_NAMES
                ]
                for row in rows
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [row.target_state is DirectionalTargetState.LONG_ADVANTAGE for row in rows],
            dtype=np.int64,
        ),
        np.asarray(
            [row.target_state is DirectionalTargetState.SHORT_ADVANTAGE for row in rows],
            dtype=np.int64,
        ),
        np.asarray([row.effective_sample_weight for row in rows], dtype=np.float64),
        tuple(row.source.timestamp_utc for row in rows),
        tuple(row.source.session_id for row in rows),
        tuple(row.weighted_anchor.anchor.prediction_id for row in rows),
    )


def split_m1d_sessions(target_view: DirectionalTargetView, dataset: M1DDataset) -> M1DSplit:
    """Strongest available chronological split: earliest train, next validation, last test."""
    starts: dict[str, datetime] = {}
    for timestamp, session in zip(dataset.timestamps_utc, dataset.session_ids, strict=True):
        starts[session] = min(starts.get(session, timestamp), timestamp)
    sessions = [
        session for session, _ in sorted(starts.items(), key=lambda item: (item[1], item[0]))
    ]
    if len(sessions) < 3:
        raise M1DTrainingError("at least three resolved sessions are required for M1D")
    unresolved_only = tuple(
        sorted({row.source.session_id for row in target_view.rows} - set(sessions))
    )
    train = dataset.subset(frozenset(sessions[:-2]))
    validation = dataset.subset(frozenset({sessions[-2]}))
    test = dataset.subset(frozenset({sessions[-1]}))
    if not train.sample_count or not validation.sample_count or not test.sample_count:
        raise M1DTrainingError("M1D chronological split produced an empty partition")
    if (
        train.timestamps_utc[-1] > validation.timestamps_utc[0]
        or validation.timestamps_utc[-1] > test.timestamps_utc[0]
    ):
        raise M1DTrainingError("M1D split is not chronological")
    return M1DSplit(train, validation, test, unresolved_only)


def train_m1d_directional_core(
    target_view: DirectionalTargetView,
    *,
    model_id: str,
    seed: int = 7,
    directional_edge_threshold: float = DEFAULT_DIRECTIONAL_EDGE_THRESHOLD,
) -> M1DTrainingResult:
    dataset = build_m1d_dataset(target_view)
    split = split_m1d_sessions(target_view, dataset)
    long = _fit(LabelSide.LONG, split.train, seed)
    short = _fit(LabelSide.SHORT, split.train, seed)
    model = DirectionalCoreModel(
        model_id, long, short, directional_edge_threshold=directional_edge_threshold
    )
    report = _report(model, dataset, split, seed)
    return M1DTrainingResult(model, dataset, split, report)


def _fit(side: LabelSide, dataset: M1DDataset, seed: int) -> XGBoostPredictor:
    targets = dataset.long_targets if side is LabelSide.LONG else dataset.short_targets
    if len(np.unique(targets)) < 2:
        raise M1DTrainingError(f"{side.value} training split requires both classes")
    from xgboost import XGBClassifier

    estimator = XGBClassifier(**{**BASELINE_XGBOOST_PARAMETERS, "random_state": seed, "seed": seed})
    estimator.fit(dataset.features, targets, sample_weight=dataset.weights)
    return XGBoostPredictor(side, V1_DIRECTIONAL_FEATURE_NAMES, estimator)


def _metrics(targets: np.ndarray, probabilities: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-15, 1 - 1e-15)
    targets = np.asarray(targets, dtype=np.int64)
    both = len(np.unique(targets)) == 2
    observed = float(np.average(targets, weights=weights))
    predicted = float(np.average(probabilities, weights=weights))
    return {
        "sample_count": int(len(targets)),
        "weighted_sample_mass": float(np.sum(weights)),
        "class_counts": {"0": int(np.sum(targets == 0)), "1": int(np.sum(targets == 1))},
        "roc_auc": float(roc_auc_score(targets, probabilities, sample_weight=weights))
        if both
        else None,
        "pr_auc": float(average_precision_score(targets, probabilities, sample_weight=weights))
        if both
        else None,
        "brier": float(brier_score_loss(targets, probabilities, sample_weight=weights)),
        "calibration_gap": abs(observed - predicted),
    }


def _report(
    model: DirectionalCoreModel, dataset: M1DDataset, split: M1DSplit, seed: int
) -> dict[str, Any]:
    partitions = {"train": split.train, "validation": split.validation, "test": split.test}
    metrics = {
        side.value: {
            name: _metrics(
                part.long_targets if side is LabelSide.LONG else part.short_targets,
                (model.long if side is LabelSide.LONG else model.short).predict_probability(
                    part.features
                ),
                part.weights,
            )
            for name, part in partitions.items()
        }
        for side in (LabelSide.LONG, LabelSide.SHORT)
    }
    return {
        "report_schema_version": M1D_TRAINING_SCHEMA_VERSION,
        "candidate_model_id": model.model_id,
        "seed": seed,
        "feature_names": list(V1_DIRECTIONAL_FEATURE_NAMES),
        "directional_edge_threshold": model.directional_edge_threshold,
        "session_split": {
            "train_sessions": sorted(set(split.train.session_ids)),
            "validation_sessions": sorted(set(split.validation.session_ids)),
            "test_sessions": sorted(set(split.test.session_ids)),
            "unresolved_only_sessions": list(split.unresolved_only_sessions),
            "limitation": (
                "three resolved sessions permit one chronological "
                "train/validation/test session each"
            ),
        },
        "dataset": {
            name: {"sample_count": part.sample_count, "weighted_mass": part.weighted_mass}
            for name, part in partitions.items()
        },
        "metrics": metrics,
        "distribution": _directional_distribution(model, split.test),
        "directional_group_usage": {
            "LONG": _group_usage(model.long),
            "SHORT": _group_usage(model.short),
        },
        "performance": _performance(model, split.test),
    }


def _directional_distribution(model: DirectionalCoreModel, dataset: M1DDataset) -> dict[str, Any]:
    p_long = model.long.predict_probability(dataset.features)
    p_short = model.short.predict_probability(dataset.features)
    edge = p_long - p_short
    directions = [model.direction_for(float(value)).value for value in edge]
    counts = {name: directions.count(name) for name in ("LONG", "SHORT", "UNCERTAIN")}
    sessions = {}
    for session in sorted(set(dataset.session_ids)):
        indexes = [i for i, value in enumerate(dataset.session_ids) if value == session]
        long_rate = sum(directions[i] == "LONG" for i in indexes) / len(indexes)
        short_rate = sum(directions[i] == "SHORT" for i in indexes) / len(indexes)
        uncertain_rate = sum(directions[i] == "UNCERTAIN" for i in indexes) / len(indexes)
        sessions[session] = {
            "sample_count": len(indexes),
            "long_rate": long_rate,
            "short_rate": short_rate,
            "uncertain_rate": uncertain_rate,
            "mean_p_long_core": float(np.mean(p_long[indexes])),
            "mean_p_short_core": float(np.mean(p_short[indexes])),
            "long_auc": _metrics(
                dataset.long_targets[indexes], p_long[indexes], dataset.weights[indexes]
            )["roc_auc"],
            "short_auc": _metrics(
                dataset.short_targets[indexes], p_short[indexes], dataset.weights[indexes]
            )["roc_auc"],
        }
    return {
        "p_long_core": _stats(p_long),
        "p_short_core": _stats(p_short),
        "directional_edge": _stats(edge),
        "rates": {name: count / len(directions) for name, count in counts.items()},
        "counts": counts,
        "per_session_stability": sessions,
        "pathological_one_sided_collapse": counts["LONG"] == 0 or counts["SHORT"] == 0,
    }


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def _performance(model: DirectionalCoreModel, dataset: M1DDataset) -> dict[str, Any]:
    from time import perf_counter_ns

    from ..domain import DirectionalFeatureSet

    views = tuple(
        DirectionalFeatureSet(
            dataset.timestamps_utc[i],
            f"m1d-{i}",
            dict(zip(V1_DIRECTIONAL_FEATURE_NAMES, dataset.features[i], strict=True)),
        )
        for i in range(min(32, dataset.sample_count))
    )
    inference: list[float] = []
    explanations: list[float] = []
    predictions = []
    for view in views:
        started = perf_counter_ns()
        prediction = model.predict(view)
        inference.append((perf_counter_ns() - started) / 1_000_000)
        predictions.append((view, prediction))
    for view, prediction in predictions[:8]:
        started = perf_counter_ns()
        model.explain(view, prediction)
        explanations.append((perf_counter_ns() - started) / 1_000_000)
    return {
        "inference_latency_ms": _latency_percentiles(inference),
        "explanation_latency_ms": _latency_percentiles(explanations),
        "model_size_bytes": model.model_size_bytes(),
    }
