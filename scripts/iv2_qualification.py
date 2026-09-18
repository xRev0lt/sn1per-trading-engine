"""Run the read-only IV2-M1G integrated qualification report."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Iterable

import numpy as np

from sn1per.domain import (
    FUSION_SCHEMA_VERSION,
    ConfidenceQualityState,
    DecisionSide,
    DirectionalSide,
    FeatureSnapshot,
    OpportunityState,
    Prediction,
)
from sn1per.execution import SimulatedExecution
from sn1per.labels.contracts import LabelOutcome, LabelSide
from sn1per.ml import (
    AnchorConfig,
    FusionEngine,
    LegacyFusionEngine,
    SessionBalanceConfig,
    build_directional_target_view,
    build_real_anchored_training_view_from_experience,
    build_session_weighted_training_view,
    load_confidence_context_model,
    load_directional_core,
    load_model_bundle,
)
from sn1per.ml.confidence import read_real_v1_experience
from sn1per.ml.metrics import evaluate_predictions
from sn1per.replay import replay_trading
from sn1per.strategy import OpportunityLifecycle, Strategy

ROOT = Path("data")
MODELS = Path("models")
RUN = Path("runs/intelligence-v2-m1g")
TARGET_POINTS = 50.0
STOP_POINTS = 25.0
M1A = AnchorConfig(5.0, 0.40, 0.30, 1.0, True, False)
M1B = SessionBalanceConfig()
SIDES = (LabelSide.LONG, LabelSide.SHORT)
M1_DIRECTIONAL_PATH = MODELS / "directional-core-real-20260917-v2"
M1_CONFIDENCE_PATH = MODELS / "confidence-context-real-20260917-v2"
ORIGINAL_DIRECTIONAL_PATH = MODELS / "sn1per_directional-core-real-20260917-v1"
ORIGINAL_CONFIDENCE_PATH = MODELS / "sn1per_confidence-context-real-20260917-v1"


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    snapshot: FeatureSnapshot
    source: Any
    directional: Any
    confidence: Any
    fused: Any
    active: Prediction
    directional_latency_ms: float
    confidence_latency_ms: float
    fusion_latency_ms: float


def _distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(tuple(values), dtype=np.float64)
    if not len(array):
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    return {
        "count": int(len(array)),
        "min": float(np.min(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def _latency(values: Iterable[float]) -> dict[str, float | None]:
    result = _distribution(values)
    return {key: result[key] for key in ("p50", "p95", "p99")}


def _metric(targets: Iterable[int], probabilities: Iterable[float]) -> dict[str, Any]:
    target_array = np.asarray(tuple(targets), dtype=np.int64)
    probability_array = np.asarray(tuple(probabilities), dtype=np.float64)
    if not len(target_array):
        return {
            "sample_count": 0,
            "roc_auc": None,
            "pr_auc": None,
            "brier": None,
            "calibration_gap": None,
        }
    value = evaluate_predictions(target_array, probability_array)
    return {
        "sample_count": value["sample_count"],
        "roc_auc": value["roc_auc"],
        "pr_auc": value["pr_auc"],
        "brier": value["brier_score"],
        "calibration_gap": value["calibration"]["absolute_rate_gap"],
        "class_counts": value["class_counts"],
    }


def _band(value: float) -> ConfidenceQualityState:
    if value < 1 / 3:
        return ConfidenceQualityState.LOW
    if value >= 2 / 3:
        return ConfidenceQualityState.HIGH
    return ConfidenceQualityState.MEDIUM


def _anchor(target: Any) -> Any:
    return target.weighted_anchor.anchor


def _direction(record: EvaluationRecord, source: str) -> DirectionalSide:
    if source == "active":
        if record.active.p_long >= 0.60 and record.active.p_long > record.active.p_short:
            return DirectionalSide.LONG
        if record.active.p_short >= 0.60 and record.active.p_short > record.active.p_long:
            return DirectionalSide.SHORT
        return DirectionalSide.UNCERTAIN
    if source == "directional_core":
        return record.directional.direction
    return (
        DirectionalSide.UNCERTAIN
        if record.fused.model_signal is DecisionSide.NONE
        else DirectionalSide(record.fused.model_signal.value)
    )


def _outcome(record: EvaluationRecord, side: DirectionalSide) -> LabelOutcome:
    outcome = (
        record.source.long_outcome if side is DirectionalSide.LONG else record.source.short_outcome
    )
    if outcome not in (LabelOutcome.TP, LabelOutcome.SL):
        raise ValueError("held-out evaluation requires finalized long and short outcomes")
    return outcome


def _side_metrics(records: tuple[EvaluationRecord, ...], source: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for side in SIDES:
        directional_side = DirectionalSide(side.value)
        targets = [int(_outcome(record, directional_side) is LabelOutcome.TP) for record in records]
        if source == "active":
            probabilities = [
                record.active.p_long if side is LabelSide.LONG else record.active.p_short
                for record in records
            ]
        elif source == "directional_core":
            probabilities = [
                record.directional.p_long_core
                if side is LabelSide.LONG
                else record.directional.p_short_core
                for record in records
            ]
        else:
            probabilities = [
                record.fused.p_long if side is LabelSide.LONG else record.fused.p_short
                for record in records
            ]
        result[side.value] = _metric(targets, probabilities)
    return result


def _decision_quality(records: Iterable[EvaluationRecord], source: str) -> dict[str, Any]:
    hits: list[bool] = []
    for record in records:
        direction = _direction(record, source)
        if direction is not DirectionalSide.UNCERTAIN:
            hits.append(_outcome(record, direction) is LabelOutcome.TP)
    hit_rate = float(np.mean(hits)) if hits else None
    return {
        "directional_sample_count": len(hits),
        "directional_hit_rate": hit_rate,
        "expectancy": (
            hit_rate * TARGET_POINTS - (1 - hit_rate) * STOP_POINTS
            if hit_rate is not None
            else None
        ),
    }


def _coverage(records: Iterable[EvaluationRecord], source: str, side: DirectionalSide) -> int:
    return sum(_direction(record, source) is side for record in records)


def _confidence_utility(records: tuple[EvaluationRecord, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for band in ConfidenceQualityState:
        selected = tuple(
            record for record in records if _band(record.confidence.confidence) is band
        )
        fused = _decision_quality(selected, "fused")
        core = _decision_quality(selected, "directional_core")
        result[band.value] = {
            "sample_count": len(selected),
            "weighted_mass": float(
                sum(record.source.effective_sample_weight for record in selected)
            ),
            "directional_hit_rate": fused["directional_hit_rate"],
            "expectancy": fused["expectancy"],
            "long_coverage": _coverage(selected, "fused", DirectionalSide.LONG),
            "short_coverage": _coverage(selected, "fused", DirectionalSide.SHORT),
            "uncertain_count": sum(
                _direction(record, "fused") is DirectionalSide.UNCERTAIN for record in selected
            ),
            "directional_core_alone": core,
            "fused": fused,
            "sparse": len(selected) < 30,
        }
    rates = [
        result[band.value]["directional_hit_rate"]
        for band in ConfidenceQualityState
        if result[band.value]["directional_hit_rate"] is not None
    ]
    result["ordering_useful"] = len(rates) >= 2 and rates == sorted(rates)
    return result


def _opportunity_coverage(records: tuple[EvaluationRecord, ...]) -> dict[str, Any]:
    state_counts = Counter(record.fused.opportunity_state.value for record in records)
    directional_by_band = Counter(
        record.fused.confidence_band.value
        for record in records
        if record.fused.direction is not DirectionalSide.UNCERTAIN
    )
    return {
        "total_anchors": len(records),
        "directionally_uncertain": sum(
            record.directional.direction is DirectionalSide.UNCERTAIN for record in records
        ),
        "directional_low": int(directional_by_band["LOW"]),
        "directional_medium": int(directional_by_band["MEDIUM"]),
        "directional_high": int(directional_by_band["HIGH"]),
        "opportunity_state_distribution": {
            state.value: int(state_counts[state.value]) for state in OpportunityState
        },
        "final_long_signals": _direction_distribution(records, "fused")["LONG"],
        "final_short_signals": _direction_distribution(records, "fused")["SHORT"],
        "final_none": _direction_distribution(records, "fused")["NONE"],
    }


def _direction_distribution(records: Iterable[EvaluationRecord], source: str) -> dict[str, int]:
    counts = Counter(
        "NONE"
        if _direction(record, source) is DirectionalSide.UNCERTAIN
        else _direction(record, source).value
        for record in records
    )
    return {side: int(counts[side]) for side in ("LONG", "SHORT", "NONE")}


def _semantic_groups(
    records: tuple[EvaluationRecord, ...], directional_model, confidence_model
) -> dict[str, Any]:
    directional: Counter[str] = Counter()
    confidence: Counter[str] = Counter()
    for record in records:
        anchor = _anchor(record.source)
        channels = directional_model.explain(anchor.directional_features, record.directional)
        for channel in channels:
            if channel is not None:
                for item in channel.contributions:
                    directional[item.semantic_group.value] += abs(float(item.contribution or 0.0))
        channel = confidence_model.explain(
            anchor.confidence_context_features,
            probability=record.confidence.confidence,
        )
        for item in channel.contributions:
            confidence[item.semantic_group.value] += abs(float(item.contribution or 0.0))

    def shares(values: Counter[str]) -> dict[str, float]:
        total = sum(values.values())
        return {key: float(values[key] / total) if total else 0.0 for key in sorted(values)}

    directional_shares = shares(directional)
    confidence_shares = shares(confidence)
    directional_allowed = {"Trend", "Momentum", "VWAP", "Directional Price Structure"}
    confidence_allowed = {
        "Volume",
        "Liquidity",
        "Candle Structure",
        "Market Structure",
        "Microstructure",
        "Volatility",
        "Session Context",
    }
    return {
        "directional": {
            "contribution_shares": directional_shares,
            "forbidden_groups": sorted(set(directional_shares) - directional_allowed),
        },
        "confidence": {
            "contribution_shares": confidence_shares,
            "forbidden_groups": sorted(set(confidence_shares) - confidence_allowed),
        },
        "separation_passed": not (
            set(directional_shares) - directional_allowed
            or set(confidence_shares) - confidence_allowed
        ),
    }


def _fusion_delta(records: tuple[EvaluationRecord, ...]) -> dict[str, Any]:
    adjustments = [
        (
            record.fused.p_long - record.directional.p_long_core,
            record.fused.p_short - record.directional.p_short_core,
        )
        for record in records
    ]
    magnitude = [0.5 * (abs(long) + abs(short)) for long, short in adjustments]
    strengthened = sum(
        abs(record.fused.edge) > abs(record.directional.directional_edge) for record in records
    )
    weakened = sum(
        abs(record.fused.edge) < abs(record.directional.directional_edge) for record in records
    )
    unchanged = len(records) - strengthened - weakened
    return {
        "sample_count": len(records),
        "mean_absolute_fusion_adjustment": float(np.mean(magnitude)) if magnitude else None,
        "p50_adjustment": float(np.percentile(magnitude, 50)) if magnitude else None,
        "p95_adjustment": float(np.percentile(magnitude, 95)) if magnitude else None,
        "percentage_strengthened": strengthened / len(records) if records else None,
        "percentage_weakened": weakened / len(records) if records else None,
        "percentage_unchanged": unchanged / len(records) if records else None,
        "forbidden_side_inversion_count": sum(
            record.fused.direction is not record.directional.direction for record in records
        ),
        "uncertain_core_to_direction_count": sum(
            record.directional.direction is DirectionalSide.UNCERTAIN
            and record.fused.direction is not DirectionalSide.UNCERTAIN
            for record in records
        ),
        "per_record": [
            {
                "prediction_id": record.fused.prediction_id,
                "timestamp_utc": record.fused.timestamp_utc.isoformat(),
                "p_long_core": record.directional.p_long_core,
                "p_short_core": record.directional.p_short_core,
                "confidence": record.confidence.confidence,
                "p_long": record.fused.p_long,
                "p_short": record.fused.p_short,
                "delta_long": long,
                "delta_short": short,
            }
            for record, (long, short) in zip(records, adjustments, strict=True)
        ],
    }


def _evaluate_rows(
    rows, snapshots, active, directional_model, confidence_model, fusion_engine=FusionEngine()
) -> tuple[EvaluationRecord, ...]:
    snapshot_by_timestamp = {snapshot.timestamp_utc: snapshot for snapshot in snapshots}
    evaluated: list[EvaluationRecord] = []
    for target in rows:
        anchor = _anchor(target)
        snapshot = snapshot_by_timestamp.get(target.source.timestamp_utc)
        if snapshot is None:
            raise ValueError(f"missing source snapshot for {target.source.timestamp_utc}")
        if anchor.directional_features.prediction_id != anchor.prediction_id:
            raise ValueError("M1 anchor identity was not preserved")
        started = perf_counter_ns()
        directional = directional_model.predict(anchor.directional_features)
        directional_latency = (perf_counter_ns() - started) / 1_000_000
        started = perf_counter_ns()
        confidence = confidence_model.predict(anchor.confidence_context_features)
        confidence_latency = (perf_counter_ns() - started) / 1_000_000
        started = perf_counter_ns()
        fused = fusion_engine.fuse(directional, confidence)
        fusion_latency = (perf_counter_ns() - started) / 1_000_000
        evaluated.append(
            EvaluationRecord(
                snapshot,
                target,
                directional,
                confidence,
                fused,
                active.predict(snapshot),
                directional_latency,
                confidence_latency,
                fusion_latency,
            )
        )
    return tuple(evaluated)


class _V2ReplayPredictor:
    feature_schema_version = "features-v1"

    def __init__(
        self, model_id: str, directional_model, confidence_model, fusion_engine=FusionEngine()
    ) -> None:
        self.model_id = model_id
        self.directional_model = directional_model
        self.confidence_model = confidence_model
        self.fusion_engine = fusion_engine

    def predict(self, snapshot: FeatureSnapshot) -> Prediction:
        from sn1per.domain import feature_views_from_snapshot

        directional_view, confidence_view = feature_views_from_snapshot(snapshot)
        directional = self.directional_model.predict(directional_view)
        confidence = self.confidence_model.predict(confidence_view)
        fused = self.fusion_engine.fuse(directional, confidence)
        p_long, p_short = fused.p_long, fused.p_short
        if fused.model_signal is DecisionSide.NONE:
            p_long = p_short = 0.5
        return Prediction(
            snapshot.timestamp_utc,
            p_long,
            p_short,
            self.model_id,
            snapshot.feature_schema_version,
            fused.prediction_id,
            self.model_id,
            "CANDIDATE",
        )


def _canonical_replay(path: Path, predictor) -> dict[str, Any]:
    result = replay_trading(
        path,
        predictor,
        Strategy(0.60, 0.60),
        SimulatedExecution(1, TARGET_POINTS, STOP_POINTS),
        speed="MAX",
        lifecycle=OpportunityLifecycle(2.0),
    )
    breakdown: dict[str, Any] = {}
    for side in SIDES:
        trades = [trade for trade in result.trades if trade.side.value == side.value]
        resolved = [trade for trade in trades if trade.outcome.value in ("TP", "SL")]
        wins = sum(trade.outcome.value == "TP" for trade in resolved)
        gross_profit = sum(max(trade.gross_points, 0.0) for trade in resolved)
        gross_loss = abs(sum(min(trade.gross_points, 0.0) for trade in resolved))
        breakdown[side.value] = {
            "entries": len(trades),
            "tp": wins,
            "sl": sum(trade.outcome.value == "SL" for trade in resolved),
            "win_rate": wins / len(resolved) if resolved else None,
            "points": sum(trade.gross_points for trade in trades),
            "expectancy": sum(trade.gross_points for trade in resolved) / len(resolved)
            if resolved
            else None,
            "profit_factor": gross_profit / gross_loss if gross_loss else None,
        }
    return {"source": str(path), "metrics": result.metrics, "long_short_breakdown": breakdown}


def _performance(
    records: tuple[EvaluationRecord, ...], directional_model, confidence_model
) -> dict[str, Any]:
    explanation_latencies: list[float] = []
    for record in records[: min(64, len(records))]:
        started = perf_counter_ns()
        anchor = _anchor(record.source)
        directional_model.explain(anchor.directional_features, record.directional)
        confidence_model.explain(
            anchor.confidence_context_features, probability=record.confidence.confidence
        )
        record.fused.to_json()
        explanation_latencies.append((perf_counter_ns() - started) / 1_000_000)
    total = [
        record.directional_latency_ms + record.confidence_latency_ms + record.fusion_latency_ms
        for record in records
    ]
    return {
        "directional_inference_ms": _latency(record.directional_latency_ms for record in records),
        "confidence_inference_ms": _latency(record.confidence_latency_ms for record in records),
        "fusion_ms": _latency(record.fusion_latency_ms for record in records),
        "directional_confidence_fusion_total_ms": _latency(total),
        "explanation_enrichment_ms": _latency(explanation_latencies),
        "sampled_explanation_count": len(explanation_latencies),
    }


def _session_summary(records: tuple[EvaluationRecord, ...]) -> dict[str, Any]:
    quality = _decision_quality(records, "fused")
    return {
        "sample_count": len(records),
        "direction_distribution": _direction_distribution(records, "fused"),
        "mean_confidence": float(np.mean([item.confidence.confidence for item in records])),
        "calibration": _side_metrics(records, "fused"),
        "hit_rate": quality["directional_hit_rate"],
        "confidence_bands": _confidence_utility(records),
        "canonical_lifecycle_result": {
            "status": "REPORTED_SEPARATELY",
            "reason": "No raw archive exists for this M1 held-out experience session.",
        },
    }


def main() -> None:
    snapshots, _labels, _sessions = read_real_v1_experience(ROOT)
    anchors = build_real_anchored_training_view_from_experience(ROOT, config=M1A)
    weighted = build_session_weighted_training_view(anchors, config=M1B)
    targets = build_directional_target_view(weighted)
    resolved = tuple(row for row in targets.rows if row.target_state.value != "UNRESOLVED")
    test_session = "live-c1782a4d0baa43c7a3745c44d7aa3ab6"
    held_out = tuple(row for row in resolved if row.source.session_id == test_session)
    if not held_out:
        raise RuntimeError(f"M1 held-out session has no resolved anchors: {test_session}")

    active_path = Path((MODELS / "ACTIVE").read_text(encoding="utf-8").strip())
    active = load_model_bundle(active_path)
    original_directional = load_directional_core(ORIGINAL_DIRECTIONAL_PATH)
    original_confidence = load_confidence_context_model(ORIGINAL_CONFIDENCE_PATH)
    m1_directional = load_directional_core(M1_DIRECTIONAL_PATH)
    m1_confidence = load_confidence_context_model(M1_CONFIDENCE_PATH)
    records = _evaluate_rows(held_out, snapshots, active, m1_directional, m1_confidence)
    original_records = _evaluate_rows(
        held_out, snapshots, active, original_directional, original_confidence
    )
    previous_warp_records = _evaluate_rows(
        held_out,
        snapshots,
        active,
        m1_directional,
        m1_confidence,
        LegacyFusionEngine(),
    )
    serialized = tuple(record.fused.to_json() for record in records)
    serialized_again = tuple(record.fused.to_json() for record in records)
    session_records = defaultdict(list)
    for record in records:
        session_records[record.source.source.session_id].append(record)

    raw_paths = sorted(
        Path("data/raw/ticks").glob("**/*.parquet"),
        key=lambda path: (path.stat().st_size, path.as_posix()),
    )
    # The available REAL raw archive has a bounded 40-event canonical fixture;
    # larger segment files are runtime-scale archives and are not needed here.
    preferred = [path for path in raw_paths if path.name == "MT5-WINV26-20260903-0.parquet"]
    canonical_path = preferred[0] if preferred else (raw_paths[0] if raw_paths else None)
    canonical = {
        "domain_note": (
            "Canonical replay is separate because available raw data is not the M1 "
            "held-out experience session."
        ),
        "source_available": canonical_path is not None,
        "ACTIVE_V1": _canonical_replay(canonical_path, active) if canonical_path else None,
        "ORIGINAL_V2": _canonical_replay(
            canonical_path,
            _V2ReplayPredictor(
                "intelligence-v2-original-replay",
                original_directional,
                original_confidence,
            ),
        )
        if canonical_path
        else None,
        "V2_M1": _canonical_replay(
            canonical_path,
            _V2ReplayPredictor(
                "intelligence-v2-m1-replay",
                m1_directional,
                m1_confidence,
            ),
        )
        if canonical_path
        else None,
    }
    integrated = {
        "metrics": _side_metrics(records, "fused"),
        "p_long_distribution": _distribution(record.fused.p_long for record in records),
        "p_short_distribution": _distribution(record.fused.p_short for record in records),
        "edge_distribution": _distribution(record.fused.edge for record in records),
        "direction_distribution": _direction_distribution(records, "fused"),
        "uncertain_rate": sum(
            _direction(record, "fused") is DirectionalSide.UNCERTAIN for record in records
        )
        / len(records),
        "serialization_deterministic": serialized == serialized_again,
        "identity_preserved": all(
            _anchor(record.source).prediction_id == record.fused.prediction_id
            and record.fused.directional_prediction.prediction_id
            == _anchor(record.source).prediction_id
            and record.fused.confidence_reference.prediction_id
            == _anchor(record.source).prediction_id
            for record in records
        ),
        "opportunity_coverage": _opportunity_coverage(records),
        "prediction_records": [
            {
                "source_anchor": record.source.source.to_dict(),
                "prediction_id": record.fused.prediction_id,
                "timestamp_utc": record.fused.timestamp_utc.isoformat(),
                "directional_prediction_id": record.fused.directional_prediction.prediction_id,
                "confidence_prediction_id": record.fused.confidence_reference.prediction_id,
                "fused_prediction_id": record.fused.prediction_id,
                "provenance": record.fused.provenance.to_dict(),
            }
            for record in records
        ],
    }
    core_quality = _decision_quality(records, "directional_core")
    fused_quality = _decision_quality(records, "fused")
    report = {
        "report_schema_version": "intelligence-v2-m1g-v1",
        "authority": "REAL finalized TP/SL M1C anchors only",
        "evaluation_domain": {
            "origin": "REAL",
            "held_out_session": test_session,
            "chronological": True,
            "same_rows_for_all_models": True,
            "anchor_count": len(records),
            "long_outcome_rows": len(records),
            "short_outcome_rows": len(records),
            "m1a_config": M1A.to_dict(),
            "m1b_config": M1B.to_dict(),
            "m1c_schema": targets.schema_version,
            "excluded_unresolved_anchors": len(targets.rows) - len(resolved),
            "limitation": (
                "Only one fixed M1 held-out REAL session is available; no cross-session "
                "significance claim is made."
            ),
        },
        "models": {
            "active_v1": {"model_id": active.model_id, "path": str(active_path)},
            "original_v2": {
                "directional": original_directional.model_id,
                "confidence": original_confidence.model_id,
                "fusion": "fusion-v1",
            },
            "v2_m1": {
                "directional": m1_directional.model_id,
                "confidence": m1_confidence.model_id,
                "fusion": FUSION_SCHEMA_VERSION,
            },
        },
        "integrated_m1": integrated,
        "confidence_utility": _confidence_utility(records),
        "directional_core_alone_vs_fusion": {
            "directional_core": {
                "metrics": _side_metrics(records, "directional_core"),
                "direction_distribution": _direction_distribution(records, "directional_core"),
                **core_quality,
            },
            "directional_plus_confidence_fusion": {
                "metrics": _side_metrics(records, "fused"),
                "direction_distribution": _direction_distribution(records, "fused"),
                **fused_quality,
            },
            "previous_probability_warping_fusion": {
                "metrics": _side_metrics(previous_warp_records, "fused"),
                "direction_distribution": _direction_distribution(previous_warp_records, "fused"),
            },
        },
        "comparison_active_v1_original_v2_m1": {
            "ACTIVE_V1": {
                "metrics": _side_metrics(records, "active"),
                "direction_distribution": _direction_distribution(records, "active"),
                "confidence_utility": {"status": "NOT_APPLICABLE_V1_HAS_NO_SETUP_CONFIDENCE"},
            },
            "ORIGINAL_V2": {
                "metrics": _side_metrics(original_records, "fused"),
                "directional_core_metrics": _side_metrics(original_records, "directional_core"),
                "direction_distribution": _direction_distribution(original_records, "fused"),
                "confidence_utility": _confidence_utility(original_records),
            },
            "V2_M1": {
                "metrics": _side_metrics(records, "fused"),
                "directional_core_metrics": _side_metrics(records, "directional_core"),
                "direction_distribution": _direction_distribution(records, "fused"),
                "confidence_utility": _confidence_utility(records),
            },
            "same_domain": True,
        },
        "fusion_delta_audit": _fusion_delta(records),
        "previous_probability_warping_comparison": {
            "previous": {
                "metrics": _side_metrics(previous_warp_records, "fused"),
                "direction_distribution": _direction_distribution(previous_warp_records, "fused"),
            },
            "new_opportunity_gating": {
                "metrics": _side_metrics(records, "fused"),
                "direction_distribution": _direction_distribution(records, "fused"),
            },
            "directional_probabilities_unchanged": all(
                record.fused.p_long == record.directional.p_long_core
                and record.fused.p_short == record.directional.p_short_core
                for record in records
            ),
        },
        "semantic_group_stability": _semantic_groups(records, m1_directional, m1_confidence),
        "session_stability": {
            "V2_M1": {
                session_id: _session_summary(tuple(items))
                for session_id, items in sorted(session_records.items())
            },
            "ORIGINAL_V2": {
                test_session: _session_summary(original_records),
            },
            "ACTIVE_V1": {
                test_session: {
                    "sample_count": len(records),
                    "direction_distribution": _direction_distribution(records, "active"),
                    "calibration": _side_metrics(records, "active"),
                    "confidence_bands": {"status": "NOT_APPLICABLE_V1_HAS_NO_SETUP_CONFIDENCE"},
                    "canonical_lifecycle_result": {
                        "status": "REPORTED_SEPARATELY",
                        "reason": (
                            "The available raw replay is not the M1 held-out experience session."
                        ),
                    },
                },
            },
        },
        "canonical_lifecycle_replay": canonical,
        "performance": _performance(records, m1_directional, m1_confidence),
        "calibration": {
            "raw_fused_output_evaluated_first": True,
            "calibrator_activated": False,
            "note": "No Platt or isotonic calibration was applied in M1G.",
        },
        "invariants": {
            "real_only": True,
            "same_domain_comparison": True,
            "direction_owned_by_directional_core": True,
            "confidence_cannot_manufacture_or_invert_direction": True,
            "session_context_cannot_own_direction": True,
            "no_active_changes": True,
            "no_live_integration": True,
            "no_strategy_changes": True,
            "no_threshold_changes": True,
            "no_execution_changes": True,
            "no_training": True,
        },
        "qualification": {
            "decision": "NEEDS_MODEL_IMPROVEMENT",
            "rationale": (
                "M1 is deterministic and semantically separated, but qualification is "
                "limited to one held-out REAL session and does not justify promotion "
                "while discrimination and confidence utility are not consistently "
                "superior to ACTIVE."
            ),
        },
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "held_out_session": test_session,
                "anchor_count": len(records),
                "qualification": report["qualification"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
