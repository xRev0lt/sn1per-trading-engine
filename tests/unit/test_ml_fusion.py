from datetime import datetime, timezone

import pytest

from sn1per.domain import (
    FUSION_FORMULA,
    ConfidenceQualityState,
    DecisionSide,
    DirectionalPrediction,
    DirectionalSide,
    FeatureDriver,
    FusedPrediction,
    FusionState,
    OpportunityQualityState,
    OpportunityState,
    SetupConfidence,
    fuse_predictions,
    fuse_predictions_legacy,
)
from sn1per.labels.contracts import LabelOutcome, LabelSide
from sn1per.ml import FusionEngine, FusionEvaluationSample, evaluate_fusion_samples

TIMESTAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _direction(direction: DirectionalSide) -> DirectionalPrediction:
    if direction is DirectionalSide.LONG:
        values = (0.80, 0.20, 0.60, 0.80)
    elif direction is DirectionalSide.SHORT:
        values = (0.20, 0.80, -0.60, 0.80)
    else:
        values = (0.51, 0.49, 0.02, 0.0)
    drivers = (
        ()
        if direction is DirectionalSide.UNCERTAIN
        else (FeatureDriver("momentum_5_norm", 0.5, 0.2),)
    )
    return DirectionalPrediction(
        "fusion-prediction",
        TIMESTAMP,
        values[0],
        values[1],
        values[2],
        direction,
        values[3],
        drivers,
        "directional-candidate",
        "features-v1",
        "directional-candidate",
    )


def _confidence(value: float) -> SetupConfidence:
    return SetupConfidence(
        "fusion-prediction",
        TIMESTAMP,
        value,
        value,
        "NORMAL",
        value,
        value,
        value,
        value,
        value,
        value,
        (FeatureDriver("volume_relative_20", 1.0, 0.1),),
        ConfidenceQualityState.MEDIUM,
        "confidence-candidate",
        "features-v1",
        "confidence-candidate",
    )


def test_fusion_preserves_directional_probability_and_gates_opportunity_quality() -> None:
    low = fuse_predictions(_direction(DirectionalSide.LONG), _confidence(0.10))
    high = fuse_predictions(_direction(DirectionalSide.LONG), _confidence(0.90))

    assert low.direction is DirectionalSide.LONG
    assert low.fusion_state is FusionState.LOW_CONFIDENCE
    assert low.p_long == pytest.approx(0.80)
    assert low.p_short == pytest.approx(0.20)
    assert low.edge == pytest.approx(0.60)
    assert low.model_signal is DecisionSide.NONE
    assert low.opportunity_state is OpportunityState.LOW_QUALITY
    assert high.direction is DirectionalSide.LONG
    assert high.fusion_state is FusionState.CONFIDENCE_SUPPORTED
    assert high.edge == pytest.approx(0.60)
    assert high.model_signal is DecisionSide.LONG
    assert high.opportunity_state is OpportunityState.HIGH_QUALITY
    assert low.opportunity_quality_state is OpportunityQualityState.POOR
    assert high.opportunity_quality_state is OpportunityQualityState.STRONG
    assert FUSION_FORMULA in low.provenance.formula


def test_fusion_preserves_short_and_cannot_invert_it() -> None:
    fused = FusionEngine().fuse(_direction(DirectionalSide.SHORT), _confidence(0.90))

    assert fused.direction is DirectionalSide.SHORT
    assert fused.model_signal is DecisionSide.SHORT
    assert fused.p_long == fused.p_long_core
    assert fused.p_short == fused.p_short_core
    assert fused.p_long < fused.p_short
    assert fused.evidence.directional_drivers[0].feature_name == "momentum_5_norm"
    assert fused.evidence.confidence_drivers[0].feature_name == "volume_relative_20"
    assert fused.evidence.confidence_group_contributions[0].semantic_group.value == "Volume"


def test_uncertain_core_stays_uncertain_even_with_high_confidence() -> None:
    fused = fuse_predictions(_direction(DirectionalSide.UNCERTAIN), _confidence(0.99))

    assert fused.direction is DirectionalSide.UNCERTAIN
    assert fused.model_signal is DecisionSide.NONE
    assert fused.fusion_state is FusionState.UNCERTAIN_DIRECTION
    assert fused.p_long == fused.p_long_core
    assert fused.p_short == fused.p_short_core
    assert fused.edge == fused.directional_edge


def test_probability_warp_is_available_only_as_explicit_legacy_compatibility() -> None:
    legacy = fuse_predictions_legacy(_direction(DirectionalSide.LONG), _confidence(0.10))

    assert legacy.edge == pytest.approx(0.36)
    assert legacy.provenance.fusion_schema_version == "fusion-v1"
    assert FusedPrediction.from_dict(legacy.to_dict()) == legacy


def test_fused_contract_serialization_is_deterministic_and_round_trips() -> None:
    fused = fuse_predictions(_direction(DirectionalSide.LONG), _confidence(0.75))

    assert fused.to_json() == fused.to_json()
    assert FusedPrediction.from_dict(fused.to_dict()) == fused
    assert fused.to_dict()["market_regime"] == "NORMAL"
    assert fused.to_dict()["provenance"]["directional_model_id"] == "directional-candidate"


def test_fusion_evaluation_reports_transitions_bands_and_calibration() -> None:
    samples = []
    for index, direction in enumerate(
        (DirectionalSide.LONG, DirectionalSide.SHORT, DirectionalSide.UNCERTAIN)
    ):
        timestamp = TIMESTAMP.replace(minute=index)
        directional = _direction(direction)
        directional = DirectionalPrediction(
            directional.prediction_id + str(index),
            timestamp,
            directional.p_long_core,
            directional.p_short_core,
            directional.directional_edge,
            directional.direction,
            directional.directional_strength,
            directional.directional_drivers,
        )
        confidence = _confidence(0.20 + index * 0.35)
        confidence = SetupConfidence(
            directional.prediction_id,
            timestamp,
            confidence.confidence,
            confidence.opportunity_quality,
            confidence.market_regime,
            confidence.volume_quality,
            confidence.liquidity_quality,
            confidence.candle_quality,
            confidence.microstructure_quality,
            confidence.volatility_quality,
            confidence.session_context_quality,
            confidence.confidence_drivers,
        )
        samples.append(
            FusionEvaluationSample(
                directional,
                confidence,
                LabelSide.LONG if index != 1 else LabelSide.SHORT,
                LabelOutcome.TP if index != 1 else LabelOutcome.SL,
                f"session-{index}",
            )
        )

    result = evaluate_fusion_samples(samples)

    assert result.report["determinism"] is True
    assert result.report["directional_preservation_audit"]["passed"] is True
    assert result.report["directional_preservation_audit"]["forbidden_transition_count"] == 0
    assert result.report["direction_distribution"] == {"LONG": 1, "SHORT": 1, "UNCERTAIN": 1}
    assert set(result.report["confidence_band_validation"]) == {"LOW", "MEDIUM", "HIGH"}
    assert result.report["metrics"]["sample_count"] == 3
