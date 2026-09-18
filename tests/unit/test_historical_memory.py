from datetime import datetime, timedelta, timezone

from sn1per.domain import (
    Decision,
    DecisionSide,
    ExplanationSnapshot,
    FeatureSnapshot,
    Prediction,
)
from sn1per.experience import ExperienceStore
from sn1per.telemetry.historical_memory import PatternMemoryIndex

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _snapshot(timestamp: datetime, model_id: str, value: float) -> ExplanationSnapshot:
    features = FeatureSnapshot(
        timestamp,
        "features-v1",
        {"return_1": value, "price_to_vwap_norm": value, "realized_volatility_10": 0.2},
        {"liquidity_activity_regime": "ACTIVE"},
    )
    prediction = Prediction(timestamp, 0.6, 0.4, model_id, "features-v1")
    return ExplanationSnapshot.from_prediction(
        features,
        prediction,
        Decision(timestamp, DecisionSide.LONG, 0.6),
    )


def _record_case(root, session_id: str, timestamp: datetime, value: float, outcome: str) -> None:
    store = ExperienceStore(root, session_id=session_id, origin="REAL", load_existing=False)
    prediction = Prediction(timestamp, 0.6, 0.4, "historical-model", "features-v1")
    snapshot = FeatureSnapshot(
        timestamp,
        "features-v1",
        {"return_1": value, "price_to_vwap_norm": value, "realized_volatility_10": 0.2},
        {"liquidity_activity_regime": "ACTIVE"},
    )
    store.record_opportunity(snapshot, prediction, Decision(timestamp, DecisionSide.LONG, 0.6))
    for side in ("LONG", "SHORT"):
        store._append(
            "labels",
            {
                "label_schema_version": "labels-v0",
                "timestamp_utc": timestamp.isoformat(),
                "side": side,
                "entry_price": 100.0,
                "target_price": 101.0,
                "stop_price": 99.0,
                "outcome": outcome if side == "LONG" else "SL",
                "outcome_timestamp_utc": (timestamp + timedelta(seconds=5)).isoformat(),
                "time_to_outcome_seconds": 5.0,
                "source_sequence": 1,
                "symbol_context": "REAL-SYMBOL",
            },
        )


def test_pattern_memory_is_real_incremental_and_excludes_current_sample(tmp_path) -> None:
    _record_case(tmp_path, "real-a", START, 0.10, "TP")
    _record_case(tmp_path, "real-b", START + timedelta(minutes=1), 0.12, "TP")
    synthetic = ExperienceStore(
        tmp_path, session_id="synthetic", origin="SYNTHETIC", load_existing=False
    )
    synthetic._append(
        "opportunities",
        {
            "timestamp_utc": (START + timedelta(minutes=2)).isoformat(),
            "model_id": "historical-model",
            "feature_schema_version": "features-v1",
            "features": {"return_1": 0.11},
            "decision_side": "LONG",
        },
    )
    target = _snapshot(START + timedelta(minutes=3), "historical-model", 0.119)
    index = PatternMemoryIndex(tmp_path)

    report = index.retrieve(target, top_k=2)
    assert report.comparable_cases == 2
    assert report.state == "AVAILABLE"
    assert [item.session_id for item in report.top_cases] == ["real-b", "real-a"]
    assert all(item.outcome_long == "TP" for item in report.top_cases)
    assert all(item.outcome_short == "SL" for item in report.top_cases)
    assert report.long_success_rate == 1.0
    assert report.short_success_rate == 0.0
    assert report.retrieval_ms >= 0
    assert report.index_bytes > 0

    again = index.retrieve(target, top_k=2)
    assert [item.to_dict() for item in again.top_cases] == [
        item.to_dict() for item in report.top_cases
    ]
    assert again.comparable_cases == report.comparable_cases


def test_pattern_memory_is_fail_soft_without_snapshot(tmp_path) -> None:
    report = PatternMemoryIndex(tmp_path).retrieve(None)
    assert report.state == "UNAVAILABLE"
    assert report.top_cases == ()


def test_historical_inspection_cannot_see_a_later_outcome(tmp_path) -> None:
    _record_case(tmp_path, "real", START, .1, "TP")
    target = _snapshot(START + timedelta(seconds=2), "historical-model", .1)
    report = PatternMemoryIndex(tmp_path).retrieve(target, top_k=1)
    assert report.top_cases[0].outcome_long is None
    assert report.long_success_rate is None
    assert report.finalized_outcomes == 0


def test_incomplete_jsonl_tail_is_retried_on_next_incremental_read(tmp_path) -> None:
    import json

    root = tmp_path / "experience"
    root.mkdir()
    path = root / "opportunities.jsonl"
    record = json.dumps({"origin": "REAL", "session_id": "partial",
                         "timestamp_utc": START.isoformat(), "decision_side": "LONG",
                         "features": {"return_1": .1}})
    path.write_text(record[:20], encoding="utf-8")
    target = _snapshot(START + timedelta(minutes=1), "model", .1)
    index = PatternMemoryIndex(tmp_path)
    assert index.retrieve(target).comparable_cases == 0
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record[20:] + "\n")
    assert index.retrieve(target).comparable_cases == 1
