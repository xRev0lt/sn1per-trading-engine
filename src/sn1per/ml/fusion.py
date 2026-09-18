"""Candidate-only Intelligence V2 deterministic fusion and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Callable, Iterable

import numpy as np

from ..domain import (
    ConfidenceQualityState,
    DirectionalPrediction,
    DirectionalSide,
    FusedPrediction,
    Fusion,
    SetupConfidence,
    fuse_predictions,
    fuse_predictions_legacy,
)
from ..labels.contracts import LabelOutcome, LabelSide
from .metrics import evaluate_predictions

FUSION_DATASET_SCHEMA_VERSION = "fusion-evaluation-v1"


class FusionEngineError(ValueError):
    """Raised when candidate fusion evidence is incomplete or unsafe."""


@dataclass(frozen=True, slots=True)
class FusionEvaluationSample:
    """One causally joined REAL outcome used only for offline evaluation."""

    directional_prediction: DirectionalPrediction
    confidence: SetupConfidence
    side: LabelSide
    outcome: LabelOutcome
    session_id: str

    @property
    def target(self) -> int:
        if self.outcome is LabelOutcome.TP:
            return 1
        if self.outcome is LabelOutcome.SL:
            return 0
        raise FusionEngineError("fusion evaluation requires finalized TP/SL outcomes")


@dataclass(frozen=True, slots=True)
class FusionEvaluationResult:
    fused_predictions: tuple[FusedPrediction, ...]
    report: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FusionEngine(Fusion):
    """Small stateless adapter exposing the V2 opportunity-gating contract."""

    def fuse(
        self,
        directional_prediction: DirectionalPrediction,
        confidence_reference: SetupConfidence,
    ) -> FusedPrediction:
        return fuse_predictions(directional_prediction, confidence_reference)


@dataclass(frozen=True, slots=True)
class LegacyFusionEngine(Fusion):
    """Compatibility adapter for evaluating the earlier probability warp."""

    def fuse(
        self,
        directional_prediction: DirectionalPrediction,
        confidence_reference: SetupConfidence,
    ) -> FusedPrediction:
        return fuse_predictions_legacy(directional_prediction, confidence_reference)


def evaluate_fusion_samples(
    samples: Iterable[FusionEvaluationSample],
    *,
    engine: Fusion = FusionEngine(),
    target_points: float = 50.0,
    stop_points: float = 25.0,
) -> FusionEvaluationResult:
    """Evaluate fused probabilities on finalized, session-held-out samples."""
    ordered = tuple(
        sorted(
            samples,
            key=lambda item: (
                item.directional_prediction.timestamp_utc,
                item.session_id,
                item.side.value,
            ),
        )
    )
    if not ordered:
        raise FusionEngineError("fusion evaluation requires at least one sample")
    if any(item.outcome not in (LabelOutcome.TP, LabelOutcome.SL) for item in ordered):
        raise FusionEngineError("fusion evaluation accepts finalized TP/SL samples only")
    fused = tuple(engine.fuse(item.directional_prediction, item.confidence) for item in ordered)
    probabilities = np.asarray(
        [
            prediction.p_long if item.side is LabelSide.LONG else prediction.p_short
            for item, prediction in zip(ordered, fused, strict=True)
        ],
        dtype=np.float64,
    )
    targets = np.asarray([item.target for item in ordered], dtype=np.int64)
    report = {
        "report_schema_version": FUSION_DATASET_SCHEMA_VERSION,
        "sample_count": len(ordered),
        "p_long_distribution": _distribution([item.p_long for item in fused]),
        "p_short_distribution": _distribution([item.p_short for item in fused]),
        "edge_distribution": _distribution([item.edge for item in fused]),
        "direction_distribution": _direction_distribution(fused),
        "metrics": _metric_summary(targets, probabilities),
        "confidence_band_validation": _confidence_band_validation(
            ordered, fused, target_points, stop_points
        ),
        "directional_preservation_audit": _directional_preservation_audit(ordered, fused),
        "determinism": _determinism_check(ordered, engine),
    }
    return FusionEvaluationResult(fused, report)


def benchmark_fusion(
    engine: Fusion,
    samples: Iterable[FusionEvaluationSample],
    *,
    stage_latency_ms: dict[str, dict[str, float | None]] | None = None,
    explanation_hook: Callable[[FusionEvaluationSample, FusedPrediction], None] | None = None,
) -> dict[str, Any]:
    """Measure fusion and optional enrichment overhead without changing state."""
    ordered = tuple(samples)
    fusion_latencies: list[float] = []
    enrichment_latencies: list[float] = []
    for sample in ordered[: min(128, len(ordered))]:
        started = perf_counter_ns()
        fused = engine.fuse(sample.directional_prediction, sample.confidence)
        fusion_latencies.append((perf_counter_ns() - started) / 1_000_000)
        started = perf_counter_ns()
        if explanation_hook is not None:
            explanation_hook(sample, fused)
        else:
            fused.to_json()
        enrichment_latencies.append((perf_counter_ns() - started) / 1_000_000)
    return {
        "fusion_latency_ms": _latency_percentiles(fusion_latencies),
        "explanation_enrichment_latency_ms": _latency_percentiles(enrichment_latencies),
        "total_directional_confidence_fusion_latency_ms": stage_latency_ms or {},
    }


def _metric_summary(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    metrics = evaluate_predictions(targets, probabilities)
    return {
        "sample_count": metrics["sample_count"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "brier": metrics["brier_score"],
        "calibration_gap": metrics["calibration"]["absolute_rate_gap"],
        "class_counts": metrics["class_counts"],
    }


def _confidence_band_validation(
    samples: tuple[FusionEvaluationSample, ...],
    fused: tuple[FusedPrediction, ...],
    target_points: float,
    stop_points: float,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for band in ConfidenceQualityState:
        indexes = [
            index
            for index, sample in enumerate(samples)
            if _confidence_band(sample.confidence.confidence) is band
        ]
        targets = np.asarray([samples[index].target for index in indexes], dtype=np.int64)
        rate = float(np.mean(targets)) if len(targets) else None
        output[band.value] = {
            "sample_count": len(indexes),
            "direction_distribution": _direction_distribution([fused[index] for index in indexes]),
            "tp_before_sl_rate": rate,
            "expectancy": (
                rate * target_points - (1 - rate) * stop_points if rate is not None else None
            ),
            "sparse": len(indexes) < 30,
        }
    return output


def _directional_preservation_audit(
    samples: tuple[FusionEvaluationSample, ...], fused: tuple[FusedPrediction, ...]
) -> dict[str, Any]:
    transitions = {
        "LONG_core_to_LONG_fusion": 0,
        "LONG_core_to_SHORT_fusion": 0,
        "LONG_core_to_UNCERTAIN_fusion": 0,
        "SHORT_core_to_SHORT_fusion": 0,
        "SHORT_core_to_LONG_fusion": 0,
        "SHORT_core_to_UNCERTAIN_fusion": 0,
        "UNCERTAIN_core_to_LONG_fusion": 0,
        "UNCERTAIN_core_to_SHORT_fusion": 0,
        "UNCERTAIN_core_to_UNCERTAIN_fusion": 0,
    }
    for sample, prediction in zip(samples, fused, strict=True):
        key = (
            f"{sample.directional_prediction.direction.value}_core_to_"
            f"{prediction.direction.value}_fusion"
        )
        transitions[key] += 1
    forbidden = sum(
        transitions[key]
        for key in (
            "LONG_core_to_SHORT_fusion",
            "SHORT_core_to_LONG_fusion",
            "UNCERTAIN_core_to_LONG_fusion",
            "UNCERTAIN_core_to_SHORT_fusion",
        )
    )
    return {
        "transitions": transitions,
        "forbidden_transition_count": forbidden,
        "passed": forbidden == 0,
    }


def _direction_distribution(predictions: Iterable[FusedPrediction]) -> dict[str, int]:
    counts = {side.value: 0 for side in DirectionalSide}
    for prediction in predictions:
        counts[prediction.direction.value] += 1
    return counts


def _confidence_band(value: float) -> ConfidenceQualityState:
    if value < 1 / 3:
        return ConfidenceQualityState.LOW
    if value >= 2 / 3:
        return ConfidenceQualityState.HIGH
    return ConfidenceQualityState.MEDIUM


def _determinism_check(samples: tuple[FusionEvaluationSample, ...], engine: Fusion) -> bool:
    left = tuple(
        engine.fuse(item.directional_prediction, item.confidence).to_json() for item in samples
    )
    right = tuple(
        engine.fuse(item.directional_prediction, item.confidence).to_json() for item in samples
    )
    return left == right


def _distribution(values: Iterable[float]) -> dict[str, float | None]:
    array = np.asarray(tuple(values), dtype=np.float64)
    if not len(array):
        return {"min": None, "p50": None, "p95": None, "max": None, "mean": None, "std": None}
    return {
        "min": float(np.min(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
    }


def _latency_percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }
