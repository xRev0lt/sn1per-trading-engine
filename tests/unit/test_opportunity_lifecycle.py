from datetime import datetime, timedelta, timezone

from sn1per.domain import Decision, DecisionSide, FeatureSnapshot, Prediction
from sn1per.strategy import OpportunityLifecycle

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _inputs(at: datetime, *, momentum: float = 1.0):
    snapshot = FeatureSnapshot(
        at,
        "features-v0",
        {
            "ema_9_20_spread": 1.0,
            "ema_20_50_spread": 1.0,
            "price_to_vwap": 1.0,
            "trend_strength": 1.0,
            "momentum_5": momentum,
            "volatility_regime": 1.0,
        },
    )
    prediction = Prediction(at, 0.8, 0.2, "model", "features-v0")
    decision = Decision(at, DecisionSide.LONG, 0.8, ("signal",))
    return snapshot, prediction, decision


def test_post_exit_cooldown_blocks_signal_but_preserves_thesis_telemetry() -> None:
    lifecycle = OpportunityLifecycle(2.0)
    snapshot, prediction, decision = _inputs(START)

    accepted, state = lifecycle.evaluate(START, snapshot, prediction, decision)
    assert accepted.side is DecisionSide.LONG
    lifecycle.on_open(START, accepted.side, snapshot)
    lifecycle.on_close(START + timedelta(seconds=1))

    blocked, state = lifecycle.evaluate(
        START + timedelta(seconds=1), snapshot, prediction, decision
    )
    assert blocked.side is DecisionSide.NONE
    assert "BLOCKED_COOLDOWN" in blocked.reason_codes
    assert state.cooldown_active is True
    assert state.cooldown_remaining_seconds == 2.0
    assert state.previous_trade_side is DecisionSide.LONG
    assert state.last_exit_timestamp_utc == START + timedelta(seconds=1)
    assert state.cooldown_until_utc == START + timedelta(seconds=3)


def test_elapsed_cooldown_allows_same_thesis_and_context_change_starts_new_thesis() -> None:
    lifecycle = OpportunityLifecycle(2.0)
    snapshot, prediction, decision = _inputs(START)
    lifecycle.evaluate(START, snapshot, prediction, decision)
    lifecycle.on_open(START, DecisionSide.LONG, snapshot)
    lifecycle.on_close(START)

    same, state = lifecycle.evaluate(
        START + timedelta(seconds=2), snapshot, prediction, decision
    )
    assert same.side is DecisionSide.LONG
    assert state.last_eligibility_reason == "cooldown_elapsed_same_thesis"
    lifecycle.on_open(START + timedelta(seconds=2), same.side, snapshot)
    assert lifecycle.state(START + timedelta(seconds=2)).same_thesis_reentry_count == 1
    lifecycle.on_close(START + timedelta(seconds=2))

    changed_snapshot, _, _ = _inputs(START + timedelta(seconds=4), momentum=-1.0)
    changed, changed_state = lifecycle.evaluate(
        START + timedelta(seconds=4), changed_snapshot, prediction, decision
    )
    assert changed.side is DecisionSide.LONG
    assert changed_state.last_eligibility_reason == "new_thesis"
    assert changed_state.current_context_key != state.current_context_key


def test_open_position_is_explicitly_blocked() -> None:
    lifecycle = OpportunityLifecycle()
    snapshot, prediction, decision = _inputs(START)
    blocked, state = lifecycle.evaluate(
        START, snapshot, prediction, decision, position_open=True
    )
    assert blocked.side is DecisionSide.NONE
    assert blocked.reason_codes[-1] == "BLOCKED_POSITION"
    assert state.last_eligibility_reason == "BLOCKED_POSITION"


def test_invalidation_rotates_thesis_after_cooldown() -> None:
    lifecycle = OpportunityLifecycle(0.0)
    snapshot, prediction, decision = _inputs(START)
    lifecycle.evaluate(START, snapshot, prediction, decision)
    lifecycle.on_open(START, DecisionSide.LONG, snapshot)
    lifecycle.on_close(START)
    lifecycle.invalidate()

    accepted, state = lifecycle.evaluate(START, snapshot, prediction, decision)
    assert accepted.side is DecisionSide.LONG
    assert state.last_eligibility_reason == "new_thesis"


def test_cooldown_uses_monotonic_elapsed_time_when_utc_clock_jumps() -> None:
    monotonic_now = [100.0]
    lifecycle = OpportunityLifecycle(2.0, monotonic_clock=lambda: monotonic_now[0])
    snapshot, prediction, decision = _inputs(START)

    lifecycle.on_open(START, DecisionSide.LONG, snapshot)
    lifecycle.on_close(START, monotonic_now=monotonic_now[0])
    monotonic_now[0] = 101.999
    blocked, state = lifecycle.evaluate(
        START + timedelta(hours=3), snapshot, prediction, decision
    )
    assert blocked.side is DecisionSide.NONE
    assert state.cooldown_active is True
    assert 0 < state.cooldown_remaining_ms < 2

    monotonic_now[0] = 102.0
    allowed, state = lifecycle.evaluate(
        START - timedelta(hours=3), snapshot, prediction, decision
    )
    assert allowed.side is DecisionSide.LONG
    assert state.cooldown_active is False
    assert state.cooldown_remaining_ms == 0
    assert state.cooldown_started_utc == START
    assert state.cooldown_duration_ms == 2000


def test_timezone_offset_does_not_change_cooldown_duration() -> None:
    local = datetime(2026, 1, 1, 9, tzinfo=timezone(timedelta(hours=-3)))
    utc = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    lifecycle = OpportunityLifecycle(2.0, monotonic_clock=lambda: 50.0)
    lifecycle.on_close(local, monotonic_now=50.0)
    state = lifecycle.state(utc, monotonic_now=50.0)
    assert state.cooldown_active is True
    assert state.cooldown_until_utc == utc + timedelta(seconds=2)


def test_restore_reconstructs_remaining_cooldown_without_persisting_monotonic() -> None:
    lifecycle = OpportunityLifecycle(2.0)
    snapshot, _, _ = _inputs(START)
    lifecycle.on_open(START, DecisionSide.LONG, snapshot)
    persisted = lifecycle.on_close(START).to_dict()

    restored_clock = [500.0]
    restored = OpportunityLifecycle(2.0, monotonic_clock=lambda: restored_clock[0])
    state = restored.restore_state(
        persisted, START + timedelta(seconds=1), monotonic_now=restored_clock[0]
    )
    assert state.cooldown_active is True
    assert state.cooldown_remaining_ms == 1000
    restored_clock[0] += 1
    assert restored.state(START + timedelta(days=1)).cooldown_active is False


def test_stale_restored_cooldown_is_cleared() -> None:
    lifecycle = OpportunityLifecycle(2.0)
    state = lifecycle.restore_state(
        {
            "cooldown_started_utc": START.isoformat(),
            "cooldown_until_utc": (START + timedelta(seconds=2)).isoformat(),
            "last_exit_timestamp_utc": START.isoformat(),
            "previous_trade_side": "LONG",
        },
        START + timedelta(seconds=2),
        monotonic_now=10.0,
    )
    assert state.cooldown_active is False
    assert state.cooldown_remaining_ms == 0
