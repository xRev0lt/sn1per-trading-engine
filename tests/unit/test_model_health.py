from datetime import datetime, timedelta, timezone

from sn1per.domain import (
    Decision,
    DecisionSide,
    ExplanationSnapshot,
    FeatureSnapshot,
    Prediction,
)
from sn1per.experience import ExperienceStore
from sn1per.telemetry.model_health import ModelHealthIndex

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _target(timestamp: datetime) -> ExplanationSnapshot:
    features = FeatureSnapshot(
        timestamp,
        "features-v1",
        {"return_1": 4.0, "price_to_vwap_norm": 4.0, "realized_volatility_10": 0.2},
    )
    prediction = Prediction(timestamp, 0.99, 0.01, "health-model", "features-v1")
    return ExplanationSnapshot.from_prediction(
        features, prediction, Decision(timestamp, DecisionSide.LONG, 0.99)
    )


def _record(root, index: int, *, origin: str = "REAL") -> None:
    timestamp = START + timedelta(minutes=index)
    store = ExperienceStore(
        root, session_id=f"session-{origin}-{index}", origin=origin, load_existing=False
    )
    value = 0.0 if index < 5 else 4.0
    p_long = 0.5 if index < 5 else 0.99
    p_short = 0.5 if index < 5 else 0.01
    prediction = Prediction(timestamp, p_long, p_short, "health-model", "features-v1")
    features = FeatureSnapshot(
        timestamp,
        "features-v1",
        {"return_1": value, "price_to_vwap_norm": value, "realized_volatility_10": 0.2},
    )
    store.record_prediction(prediction)
    store.record_opportunity(features, prediction, Decision(timestamp, DecisionSide.LONG, p_long))


def test_health_is_real_only_temporal_and_detects_drift(tmp_path) -> None:
    for index in range(55):
        _record(tmp_path, index)
    _record(tmp_path, 100, origin="SYNTHETIC")

    report = ModelHealthIndex(tmp_path).evaluate(
        _target(START + timedelta(minutes=55)),
        telemetry_age_seconds=1.0,
        evaluated_at=START + timedelta(hours=2),
    )

    assert report.state == "DRIFT"
    assert report.real_sample_count == 50
    assert "FEATURE_DRIFT_HIGH" in report.reasons
    assert "DIRECTIONAL_COLLAPSE" in report.reasons
    assert report.reference["source"] == "TRAILING_REAL_BASELINE"
    assert report.reference["sample_count"] == 5
    assert report.calibration["sample_count"] == 0
    assert report.executed_performance["state"] == "UNAVAILABLE"
    payload = report.to_dict()
    assert payload["health_schema_version"] == "model-health-v1"


def test_health_is_explicitly_insufficient_without_real_samples(tmp_path) -> None:
    _record(tmp_path, 0, origin="SYNTHETIC")
    report = ModelHealthIndex(tmp_path).evaluate(_target(START + timedelta(minutes=1)))
    assert report.state == "INSUFFICIENT_DATA"
    assert report.reasons == ("INSUFFICIENT_REAL_SAMPLES",)
