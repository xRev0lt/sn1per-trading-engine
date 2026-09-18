from datetime import datetime, timezone

import pytest

from sn1per.domain import (
    V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
    V1_DIRECTIONAL_FEATURE_NAMES,
    V1_FEATURE_OWNERSHIP,
    DecisionSide,
    DirectionalFeatureSet,
    DirectionalPrediction,
    DirectionalSide,
    FeatureDriver,
    FeatureOwnership,
    FeatureSnapshot,
    FusedPrediction,
    OpportunityState,
    Prediction,
    SetupConfidence,
    feature_views_from_snapshot,
    fuse_predictions,
)
from sn1per.features import FEATURE_OWNERSHIP, V1_FEATURE_NAMES
from sn1per.strategy import Strategy

TIMESTAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _directional(direction: DecisionSide = DecisionSide.LONG) -> DirectionalPrediction:
    if direction in (DecisionSide.LONG, DirectionalSide.LONG):
        values = (0.70, 0.30, 0.40, 0.80)
        drivers = (FeatureDriver("momentum_5_norm", 0.5),)
    elif direction in (DecisionSide.SHORT, DirectionalSide.SHORT):
        values = (0.30, 0.70, -0.40, 0.80)
        drivers = (FeatureDriver("momentum_5_norm", -0.5),)
    else:
        values = (0.55, 0.45, 0.10, 0.0)
        drivers = ()
    return DirectionalPrediction(
        "prediction-1", TIMESTAMP, *values[:3], direction, values[3], drivers
    )


def _confidence() -> SetupConfidence:
    return SetupConfidence(
        "prediction-1",
        TIMESTAMP,
        confidence=0.75,
        opportunity_quality=0.60,
        market_regime="NORMAL",
        volume_quality=0.70,
        liquidity_quality=0.80,
        candle_quality=0.50,
        microstructure_quality=0.60,
        volatility_quality=0.70,
        session_context_quality=0.90,
        confidence_drivers=(FeatureDriver("volume_relative_20", 1.2),),
    )


def test_v1_feature_ownership_is_complete_explicit_and_deterministic() -> None:
    assert tuple(sorted(V1_FEATURE_NAMES)) == tuple(sorted(FEATURE_OWNERSHIP))
    assert FEATURE_OWNERSHIP == V1_FEATURE_OWNERSHIP
    assert set(V1_DIRECTIONAL_FEATURE_NAMES).isdisjoint(V1_CONFIDENCE_CONTEXT_FEATURE_NAMES)
    assert tuple(sorted(V1_DIRECTIONAL_FEATURE_NAMES)) == V1_DIRECTIONAL_FEATURE_NAMES
    assert tuple(sorted(V1_CONFIDENCE_CONTEXT_FEATURE_NAMES)) == V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
    assert all(owner is not FeatureOwnership.SHARED for owner in FEATURE_OWNERSHIP.values())


def test_session_context_only_view_cannot_enter_directional_core() -> None:
    snapshot = FeatureSnapshot(
        TIMESTAMP,
        "features-v1",
        numeric_features={
            "minutes_since_session_open": 20.0,
            "normalized_session_progress": 0.25,
            "session_progress_sin": 1.0,
            "session_progress_cos": 0.0,
        },
    )
    directional, confidence = feature_views_from_snapshot(snapshot)

    assert directional.features == {}
    assert set(confidence.features) == set(snapshot.numeric_features)
    with pytest.raises(ValueError, match="not owned by DIRECTIONAL"):
        DirectionalFeatureSet(
            TIMESTAMP,
            directional.prediction_id,
            {"minutes_since_session_open": 20.0},
        )


def test_confidence_has_no_direction_and_fusion_rejects_confidence_only_state() -> None:
    confidence = _confidence()

    assert not hasattr(confidence, "direction")
    with pytest.raises(TypeError, match="DirectionalPrediction"):
        fuse_predictions(confidence, confidence)  # type: ignore[arg-type]


def test_uncertain_direction_remains_none_after_fusion() -> None:
    uncertain = _directional(DecisionSide.NONE)
    fused = fuse_predictions(uncertain, _confidence())

    assert fused.direction is DirectionalSide.UNCERTAIN
    assert fused.model_signal is DecisionSide.NONE
    assert fused.opportunity_state is OpportunityState.NO_DIRECTION
    assert fused.p_long == uncertain.p_long_core
    assert fused.p_short == uncertain.p_short_core


def test_directional_core_cannot_record_session_driver() -> None:
    with pytest.raises(ValueError, match="directionally owned"):
        DirectionalPrediction(
            "prediction-1",
            TIMESTAMP,
            0.70,
            0.30,
            0.40,
            DecisionSide.LONG,
            0.80,
            (FeatureDriver("normalized_session_progress", 0.25),),
        )


def test_v2_serialization_is_canonical_and_round_trips() -> None:
    fused = fuse_predictions(_directional(), _confidence())

    assert fused.to_json() == fused.to_json()
    assert FusedPrediction.from_dict(fused.to_dict()) == fused
    assert '"confidence_reference"' in fused.to_json()
    assert fused.to_json().find('"confidence_reference"') < fused.to_json().find('"direction"')


def test_v1_prediction_and_strategy_contract_remain_operational() -> None:
    prediction = Prediction(TIMESTAMP, 0.80, 0.20, "active-v1", "features-v1")

    assert Strategy(0.60, 0.60).decide(prediction).side is DecisionSide.LONG
