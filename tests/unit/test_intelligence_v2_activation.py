from datetime import datetime, timezone
from pathlib import Path

from sn1per.cockpit.model_brain import brain_payload
from sn1per.domain import (
    Decision,
    DecisionSide,
    ExplanationSnapshot,
    FeatureSnapshot,
    Prediction,
)
from sn1per.experience import ExperienceStore
from sn1per.features.schema import V1_FEATURE_NAMES
from sn1per.live import resolve_live_model
from sn1per.ml import ModelRegistry
from sn1per.strategy import Strategy
from sn1per.telemetry import ModelLiveTelemetry, TelemetryLiveness

TIMESTAMP = datetime(2026, 9, 17, tzinfo=timezone.utc)


def _v2_prediction(signal: DecisionSide = DecisionSide.NONE) -> Prediction:
    return Prediction(
        TIMESTAMP,
        0.80,
        0.20,
        "intelligence-v2-test",
        "features-v1",
        "prediction-v2",
        "intelligence-v2-test",
        "EXPLORATORY",
        "V2",
        "directional-v2",
        "confidence-v2",
        0.80,
        0.20,
        0.75,
        0.75,
        "HIGH",
        "HIGH_QUALITY",
        signal,
    )


def test_v2_strategy_honors_setup_suppression_but_remains_action_authority() -> None:
    blocked = Strategy(0.60, 0.60).decide(_v2_prediction())
    eligible = Strategy(0.60, 0.60).decide(_v2_prediction(DecisionSide.LONG))

    assert blocked.side is DecisionSide.NONE
    assert blocked.reason_codes == ("v2_setup_not_actionable",)
    assert eligible.side is DecisionSide.LONG
    assert eligible.reason_codes == ("long_threshold",)


def test_v2_explanation_metadata_round_trips_and_separates_branches() -> None:
    snapshot = FeatureSnapshot(TIMESTAMP, "features-v1", {name: 0.0 for name in V1_FEATURE_NAMES})
    prediction = _v2_prediction()
    explanation = ExplanationSnapshot.from_prediction(
        snapshot,
        prediction,
        Decision(TIMESTAMP, DecisionSide.NONE, 0.8, ("v2_setup_not_actionable",)),
        intelligence_v2={
            "intelligence_version": "V2",
            "directional_groups": ["Trend", "Momentum", "VWAP", "Directional Price Structure"],
            "confidence_groups": ["Volume", "Liquidity", "Session Context"],
            "model_signal": "NONE",
        },
    )
    restored = ExplanationSnapshot.from_dict(explanation.to_dict())

    assert restored.intelligence_v2 == explanation.intelligence_v2
    assert "Session Context" not in restored.intelligence_v2["directional_groups"]
    assert "Session Context" in restored.intelligence_v2["confidence_groups"]


def test_model_live_payload_exposes_v2_architecture_ownership() -> None:
    snapshot = FeatureSnapshot(TIMESTAMP, "features-v1", {name: 0.0 for name in V1_FEATURE_NAMES})
    explanation = ExplanationSnapshot.from_prediction(
        snapshot,
        _v2_prediction(),
        Decision(TIMESTAMP, DecisionSide.NONE, 0.8),
        intelligence_v2={
            "intelligence_version": "V2",
            "directional_groups": ["Trend", "Momentum", "VWAP", "Directional Price Structure"],
            "confidence_groups": ["Volume", "Liquidity", "Session Context"],
        },
    )
    telemetry = ModelLiveTelemetry(
        TelemetryLiveness.ONLINE,
        TIMESTAMP,
        0.0,
        explanation,
        (),
        (),
        {},
        {},
        False,
        current_cycle=None,
    )

    architecture = brain_payload(telemetry)["architecture"]

    assert architecture["directional_groups"] == [
        "Trend",
        "Momentum",
        "VWAP",
        "Directional Price Structure",
    ]
    assert "Session Context" in architecture["confidence_groups"]
    assert "Session Context" not in architecture["directional_groups"]


def test_v2_registry_activation_and_real_rollback_resolution(tmp_path: Path) -> None:
    root = tmp_path / "models"
    previous = root / "previous"
    candidate = root / "candidate"
    previous.mkdir(parents=True)
    (previous / "metadata.json").write_text(
        '{"model_id":"intelligence-v1-real-20260915-r2"}', encoding="utf-8"
    )
    (candidate / "directional").mkdir(parents=True)
    (candidate / "confidence").mkdir(parents=True)
    (candidate / "feature_ownership.json").write_text("{}", encoding="utf-8")
    for path in (
        candidate / "directional" / "long.ubj",
        candidate / "directional" / "short.ubj",
        candidate / "confidence" / "confidence.ubj",
    ):
        path.write_bytes(b"fixture")
    (candidate / "metadata.json").write_text(
        __import__("json").dumps(
            {
                "model_id": "intelligence-v2-real-20260917-r1",
                "model_architecture": "intelligence-v2",
                "bundle_schema_version": "intelligence-v2-bundle-v1",
                "feature_schema_version": "features-v1",
                    "dataset_schema_version": "dataset-v0",
                    "feature_names": list(V1_FEATURE_NAMES),
                    "sides": ["LONG", "SHORT"],
                    "promotion": {"scope": "DEMO_EXPLORATION"},
                }
        ),
        encoding="utf-8",
    )
    registry = ModelRegistry(root)
    registry.active_pointer.write_text(str(previous.resolve()), encoding="utf-8")

    registry.activate(candidate, reason="test_demo_activation")
    loaded = {}
    demo = resolve_live_model(
        None,
        model_root=root,
        account_is_demo=True,
        loader=lambda path: loaded.setdefault(
            Path(path).resolve(), type("P", (), {"model_id": "v2"})()
        ),
    )
    real = resolve_live_model(
        None,
        model_root=root,
        account_is_demo=False,
        loader=lambda path: type("P", (), {"model_id": Path(path).name})(),
    )

    assert registry.previous_active() == previous.resolve()
    assert demo.predictor.model_id == "v2"
    assert real.predictor.model_id == "previous"
    assert real.explicit


def test_v2_experience_records_include_session_provenance(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path, session_id="live-v2", origin="REAL", load_existing=False)
    prediction = _v2_prediction(DecisionSide.LONG)
    snapshot = FeatureSnapshot(TIMESTAMP, "features-v1", {name: 0.0 for name in V1_FEATURE_NAMES})
    decision = Decision(TIMESTAMP, DecisionSide.LONG, 0.8, ("long_threshold",))
    provenance = {
        "intelligence_version": "V2",
        "directional_model_id": "directional-v2",
        "confidence_model_id": "confidence-v2",
        "feature_schema": "features-v1",
        "prediction_id": prediction.prediction_id,
        "cycle_id": "cycle-000000000001",
    }

    store.record_prediction(prediction, cycle_id="cycle-000000000001")
    store.record_decision(decision, model_id=prediction.model_id, provenance=provenance)
    store.record_opportunity(snapshot, prediction, decision, provenance=provenance)

    assert store.read_records("predictions")[0]["intelligence_version"] == "V2"
    assert store.read_records("predictions")[0]["cycle_id"] == "cycle-000000000001"
    assert store.read_records("decisions")[0]["confidence_model_id"] == "confidence-v2"
    assert store.read_records("opportunities")[0]["directional_model_id"] == "directional-v2"
