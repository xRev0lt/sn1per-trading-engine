import json
from datetime import datetime, timedelta, timezone

import sn1per.telemetry.model_live as model_live_module
from sn1per.domain import (
    Decision,
    DecisionSide,
    ExplanationSnapshot,
    FeatureSnapshot,
    LiveDecisionCycle,
    Prediction,
)
from sn1per.telemetry import (
    ModelLiveReadModel,
    TelemetryLiveness,
    diagnose_model_live_parity,
    read_model_live,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _explanation(index: int, trend: float = 1.0) -> ExplanationSnapshot:
    timestamp = START + timedelta(seconds=index)
    snapshot = FeatureSnapshot(
        timestamp,
        "features-v0",
        {"ema_9": trend, "return_1": trend, "volume_current": 1.0},
        {"liquidity_activity_regime": "ACTIVE"},
    )
    prediction = Prediction(timestamp, 0.7, 0.3, "model-1", "features-v0")
    decision = Decision(timestamp, DecisionSide.LONG, 0.7)
    return ExplanationSnapshot.from_prediction(snapshot, prediction, decision)


def test_model_live_read_model_is_bounded_atomic_and_typed(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path, history_limit=2)
    try:
        first = _explanation(0)
        second = _explanation(1, -1.0)
        publisher.update(first)
        publisher.update(second)
        publisher.update(_explanation(2))
        publisher.flush()

        telemetry = read_model_live(path, now=datetime.now(timezone.utc))
        assert telemetry.runtime_status is TelemetryLiveness.ONLINE
        assert (
            telemetry.current_snapshot.prediction_id == telemetry.recent_history[-1].prediction_id
        )
        assert len(telemetry.recent_history) == 2
        assert len(telemetry.recent_probability_history) == 2
        assert len(telemetry.recent_decisions) == 2
        assert telemetry.recent_history[0].snapshot is not None
        assert telemetry.recent_history[0].snapshot.to_dict() == second.to_dict()
        assert telemetry.recent_history[-1].snapshot is not None
        assert telemetry.recent_history[-1].snapshot.to_dict() == _explanation(2).to_dict()
        assert telemetry.recent_state_changes
        assert path.read_text(encoding="utf-8").endswith("\n")
        assert json.loads(path.read_text(encoding="utf-8"))["history_limit"] == 2
    finally:
        publisher.close()


def test_model_live_stale_and_offline_states_preserve_last_snapshot(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    publisher.update(_explanation(0))
    publisher.flush()
    online = read_model_live(path)
    assert online.last_updated_utc is not None

    stale = read_model_live(path, now=online.last_updated_utc + timedelta(seconds=11))
    offline = read_model_live(path, now=online.last_updated_utc + timedelta(seconds=31))
    assert stale.runtime_status is TelemetryLiveness.STALE
    assert offline.runtime_status is TelemetryLiveness.OFFLINE
    assert stale.current_is_historical is True
    assert offline.current_snapshot is not None
    publisher.mark_offline()
    assert read_model_live(path).runtime_status is TelemetryLiveness.OFFLINE
    publisher.close()


def test_model_live_reader_is_fail_soft_for_missing_and_legacy_fields(tmp_path) -> None:
    missing = read_model_live(tmp_path / "missing.json")
    assert missing.runtime_status is TelemetryLiveness.OFFLINE
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"runtime_status": "OFFLINE"}), encoding="utf-8")
    legacy = read_model_live(path)
    assert legacy.runtime_status is TelemetryLiveness.OFFLINE
    assert legacy.current_snapshot is None


def test_model_live_cycles_are_lossless_and_monotonic(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    explanation = _explanation(0)
    cycle = LiveDecisionCycle(
        10,
        "cycle-000000000010",
        explanation.prediction_id,
        explanation.timestamp_utc,
        explanation.timestamp_utc,
        explanation.p_long,
        explanation.p_short,
        explanation.directional_edge,
        explanation,
        DecisionSide.LONG,
        "ENTRY_LONG",
        True,
        ("long_threshold",),
        {"last_eligibility_reason": "initial_eligibility"},
        None,
        True,
        "ACCEPTED",
        "accepted",
        10009,
        123,
        456,
        execution_id="exec-cycle-000000000010",
        execution_mode="POST_FILL_STOPS",
    )
    try:
        publisher.update_cycle(cycle)
        publisher.update_cycle(cycle.__class__(
            9, cycle.cycle_id, cycle.prediction_id, cycle.market_event_timestamp_utc,
            cycle.prediction_timestamp_utc, cycle.p_long, cycle.p_short,
            cycle.directional_edge, cycle.explanation, cycle.model_signal,
            "REJECTED", cycle.strategy_eligible, cycle.threshold_evidence,
        ))
        publisher.flush()
        telemetry = read_model_live(path)
        assert telemetry.current_cycle == cycle
        assert telemetry.recent_history[-1].cycle == cycle
        assert LiveDecisionCycle.from_dict(cycle.to_dict()) == cycle
    finally:
        publisher.close()


def test_model_live_parity_report_is_zero_for_published_cycles(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    explanation = _explanation(0)
    cycle = LiveDecisionCycle(
        1, "cycle-000000000001", explanation.prediction_id,
        explanation.timestamp_utc, explanation.timestamp_utc,
        explanation.p_long, explanation.p_short, explanation.directional_edge,
        explanation, DecisionSide.LONG, "ENTRY_LONG", True,
    )
    try:
        publisher.update_cycle(cycle)
        publisher.flush()
        report = diagnose_model_live_parity((cycle,), read_model_live(path))
        assert report.passed
        assert report.unexplained_mismatches == 0
    finally:
        publisher.close()


def test_model_live_writer_survives_transient_replace_lock(tmp_path, monkeypatch) -> None:
    path = tmp_path / "model_live.json"
    real_write = model_live_module._atomic_write
    attempts = 0

    def flaky_write(target, payload):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError(5, "locked")
        real_write(target, payload)

    monkeypatch.setattr(model_live_module, "_atomic_write", flaky_write)
    publisher = ModelLiveReadModel(path)
    try:
        publisher.update(_explanation(0))
        publisher.flush()
        assert attempts >= 3  # current state and companion history each publish atomically
        assert read_model_live(path).current_snapshot is not None
    finally:
        publisher.close()


def test_model_live_atomic_writer_rejects_cross_process_stale_frame(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    try:
        publisher.update(_explanation(0))
        publisher.flush()
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["current_cycle"]["cycle_sequence"] = 0
        model_live_module._atomic_write(path, payload)
        assert read_model_live(path).current_cycle.cycle_sequence == 1
    finally:
        publisher.close()


def test_model_live_summary_history_keeps_chart_data_without_details(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    try:
        publisher.update(_explanation(0))
        publisher.flush()
        telemetry = read_model_live(path, include_history="summary")
        assert telemetry.recent_history
        assert telemetry.recent_history[-1].snapshot is None
        detailed = read_model_live(path, include_history=True)
        assert telemetry.recent_history[-1].cycle is not None
        assert telemetry.recent_history[-1].cycle.explanation is None
        assert (
            telemetry.recent_history[-1].cycle.cycle_id
            == detailed.recent_history[-1].cycle.cycle_id
        )
        assert telemetry.recent_probability_history[-1].p_long == _explanation(0).p_long
    finally:
        publisher.close()


def test_malformed_optional_history_is_isolated_and_reader_bounds_payload(tmp_path) -> None:
    path = tmp_path / "malformed.json"
    path.write_text(json.dumps({
        "history_limit": "invalid", "recent_history": [
            {"semantic_states": [1]}, {"semantic_states": {}, "decision": "NONE",
                                      "p_long": .5, "p_short": .5}
        ], "current_snapshot": _explanation(0).to_dict(),
    }), encoding="utf-8")
    result = read_model_live(path)
    assert result.current_snapshot == _explanation(0)
    assert len(result.recent_history) == 1
    path.write_bytes(b"\xff\xfe")
    assert read_model_live(path).runtime_status is TelemetryLiveness.OFFLINE


def test_live_pid_lock_is_never_probed_using_windows_kill(tmp_path, monkeypatch) -> None:
    import os
    import time

    path = tmp_path / "writer.lock"
    path.write_text("1234", encoding="ascii")
    os.utime(path, (time.time() - 60, time.time() - 60))
    monkeypatch.setattr(model_live_module, "_pid_is_alive", lambda pid: pid == 1234)
    model_live_module._remove_dead_lock(path)
    assert path.exists()
    monkeypatch.setattr(model_live_module, "_pid_is_alive", lambda pid: False)
    model_live_module._remove_dead_lock(path)
    assert not path.exists()


def test_broker_position_block_is_part_of_same_cycle(tmp_path) -> None:
    from types import SimpleNamespace

    from sn1per.domain import MarketEvent
    from sn1per.execution.live import LiveExecutionStatus
    from sn1per.live.observer import _decision_cycle

    explanation = _explanation(1)
    prediction = Prediction(explanation.timestamp_utc, .7, .3, "model-1", "features-v0")
    decision = Decision(explanation.timestamp_utc, DecisionSide.LONG, .7)
    event = MarketEvent(explanation.timestamp_utc, 100, 101, 100)
    cycle = _decision_cycle(1, event, prediction, explanation, decision, decision, None,
                            SimpleNamespace(status=LiveExecutionStatus.BLOCKED_POSITION))
    assert cycle.final_action == "BLOCKED_POSITION"
    assert cycle.block_reason == "BLOCKED_POSITION"
    assert cycle.model_signal is DecisionSide.LONG
    assert not cycle.execution_attempted


def test_same_cycle_older_publication_cannot_restore_online_after_offline(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    publisher.update(_explanation(0))
    publisher.flush()
    older = json.loads(path.read_text(encoding="utf-8"))
    publisher.close()
    newest = json.loads(path.read_text(encoding="utf-8"))
    assert newest["runtime_status"] == "OFFLINE"
    model_live_module._atomic_write(path, older)
    assert json.loads(path.read_text(encoding="utf-8")) == newest


def test_nonfinite_snapshot_is_unavailable(tmp_path) -> None:
    snapshot = _explanation(0).to_dict()
    snapshot["p_long"] = float("nan")
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"current_snapshot": snapshot}), encoding="utf-8")
    assert read_model_live(path).current_snapshot is None


def test_core_is_visible_before_explanation_and_late_detail_never_regresses(tmp_path) -> None:
    from dataclasses import replace

    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    try:
        publisher.update(_explanation(0))
        publisher.flush()
        first = read_model_live(path).current_cycle
        core = replace(first, cycle_sequence=2, cycle_id="cycle-000000000002",
                       explanation=None)
        publisher.update_cycle(core)
        publisher.flush()
        pending = read_model_live(path)
        assert pending.current_cycle == core
        assert pending.current_snapshot.p_long == core.p_long
        assert pending.current_snapshot.features == ()
        assert pending.current_snapshot.market_context["explanation_state"] == "PENDING"
        publisher.enrich_cycle(first, first.explanation)
        publisher.flush()
        assert read_model_live(path).current_cycle.cycle_sequence == 2
        publisher.enrich_cycle(core, first.explanation)
        publisher.flush()
        enriched = read_model_live(path)
        assert enriched.current_cycle.explanation == first.explanation
        assert enriched.current_cycle.cycle_sequence == 2
        compact = json.loads(path.read_text())
        assert all("snapshot" not in row for row in compact["recent_history"])
        assert path.with_name("model_live.history.json").exists()
    finally:
        publisher.close()


def test_corrupt_companion_cannot_replace_authoritative_history(tmp_path) -> None:
    path = tmp_path / "model_live.json"
    publisher = ModelLiveReadModel(path)
    try:
        publisher.update(_explanation(0))
        publisher.update(_explanation(1))
        publisher.flush()
        history_path = path.with_name("model_live.history.json")
        payload = json.loads(history_path.read_text())
        payload["recent_history"][0]["cycle"]["final_action"] = "ENTRY_SHORT"
        history_path.write_text(json.dumps(payload))
        result = read_model_live(path)
        assert result.recent_history[0].cycle.final_action != "ENTRY_SHORT"
        original = json.loads(path.read_text())["recent_history"][0]["cycle"]
        payload["recent_history"][0]["cycle"] = original
        payload["recent_history"][0]["snapshot"]["prediction_id"] = "another-prediction"
        history_path.write_text(json.dumps(payload))
        assert read_model_live(path).recent_history[0].snapshot is None
        for malformed in (None, 7, {"bad": 1}):
            history_path.write_text(json.dumps({"recent_history": malformed}))
            assert read_model_live(path).current_snapshot == _explanation(1)
        current = json.loads(path.read_text())
        current["current_cycle"]["explanation"] = None
        current["current_cycle"]["p_long"] = float("nan")
        path.write_text(json.dumps(current))
        assert read_model_live(path).current_snapshot is None
    finally:
        publisher.close()
