"""Small, causal opportunity/thesis lifecycle shared by LIVE and REPLAY."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from typing import Any, Callable, Mapping

from ..domain import Decision, DecisionSide, FeatureSnapshot, Prediction


@dataclass(frozen=True, slots=True)
class LifecycleState:
    """Serializable lifecycle telemetry for status and experience records."""

    cooldown_active: bool
    cooldown_remaining_seconds: float
    cooldown_until_utc: datetime | None
    previous_trade_side: DecisionSide | None
    same_thesis_reentry_count: int
    last_exit_timestamp_utc: datetime | None
    current_thesis_id: str | None
    current_context_key: str | None
    last_eligibility_reason: str
    cooldown_started_utc: datetime | None = None
    cooldown_duration_ms: float = 0.0
    cooldown_remaining_ms: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "cooldown_active": self.cooldown_active,
            "cooldown_remaining_seconds": self.cooldown_remaining_seconds,
            "cooldown_until_utc": (
                self.cooldown_until_utc.isoformat() if self.cooldown_until_utc else None
            ),
            "previous_trade_side": (
                self.previous_trade_side.value if self.previous_trade_side else None
            ),
            "same_thesis_reentry_count": self.same_thesis_reentry_count,
            "last_exit_timestamp_utc": (
                self.last_exit_timestamp_utc.isoformat()
                if self.last_exit_timestamp_utc
                else None
            ),
            "current_thesis_id": self.current_thesis_id,
            "current_context_key": self.current_context_key,
            "last_eligibility_reason": self.last_eligibility_reason,
            "cooldown_started_utc": (
                self.cooldown_started_utc.isoformat() if self.cooldown_started_utc else None
            ),
            "cooldown_duration_ms": self.cooldown_duration_ms,
            "cooldown_remaining_ms": self.cooldown_remaining_ms,
        }


def context_key(snapshot: FeatureSnapshot) -> str:
    """Build a compact context identity from causal structure signs."""
    values = snapshot.numeric_features

    def sign(name: str) -> int:
        value = float(values.get(name, 0.0))
        return 1 if value > 0 else -1 if value < 0 else 0

    raw = (
        sign("ema_9_20_spread_norm") or sign("ema_9_20_spread"),
        sign("ema_20_50_spread_norm") or sign("ema_20_50_spread"),
        sign("price_to_vwap_norm") or sign("price_to_vwap"),
        sign("trend_strength"),
        sign("momentum_5_norm") or sign("momentum_5"),
        sign("volatility_regime"),
    )
    return sha256(repr(raw).encode("ascii")).hexdigest()[:16]


@dataclass(slots=True)
class OpportunityLifecycle:
    """Track one open thesis and prevent immediate identical re-entry."""

    post_exit_cooldown_seconds: float = 2.0
    _open: bool = False
    _thesis_id: str | None = None
    _context_key: str | None = None
    _side: DecisionSide | None = None
    _last_exit: datetime | None = None
    _cooldown_until: datetime | None = None
    _reentry_count: int = 0
    _last_reason: str = "initial_eligibility"
    _thesis_sequence: int = 0
    monotonic_clock: Callable[[], float] | None = field(default=None, repr=False, compare=False)
    _cooldown_started: datetime | None = field(default=None, init=False, repr=False)
    _cooldown_deadline_monotonic: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.post_exit_cooldown_seconds < 0:
            raise ValueError("post-exit cooldown must not be negative")

    @property
    def is_open(self) -> bool:
        return self._open

    def state(self, now: datetime, *, monotonic_now: float | None = None) -> LifecycleState:
        now = self._utc(now)
        current_monotonic = self._clock_now(now, monotonic_now)
        if self._cooldown_until and self._cooldown_deadline_monotonic is None:
            # A restart cannot restore a raw monotonic value. Reconstruct once
            # from persisted UTC audit data, then use monotonic time thereafter.
            wall_remaining = max(0.0, (self._cooldown_until - now).total_seconds())
            self._cooldown_deadline_monotonic = current_monotonic + wall_remaining
        remaining = (
            max(0.0, self._cooldown_deadline_monotonic - current_monotonic)
            if self._cooldown_deadline_monotonic is not None
            else 0.0
        )
        duration_ms = self.post_exit_cooldown_seconds * 1000.0
        return LifecycleState(
            cooldown_active=remaining > 0,
            cooldown_remaining_seconds=remaining,
            cooldown_until_utc=self._cooldown_until,
            previous_trade_side=self._side,
            same_thesis_reentry_count=self._reentry_count,
            last_exit_timestamp_utc=self._last_exit,
            current_thesis_id=self._thesis_id,
            current_context_key=self._context_key,
            last_eligibility_reason=self._last_reason,
            cooldown_started_utc=self._cooldown_started,
            cooldown_duration_ms=duration_ms,
            cooldown_remaining_ms=remaining * 1000.0,
        )

    def evaluate(
        self,
        timestamp: datetime,
        snapshot: FeatureSnapshot,
        prediction: Prediction,
        decision: Decision,
        *,
        position_open: bool | None = None,
        monotonic_now: float | None = None,
    ) -> tuple[Decision, LifecycleState]:
        """Apply lifecycle eligibility while preserving prediction/decision capture."""
        now = self._utc(timestamp)
        key = context_key(snapshot)
        open_position = self._open if position_open is None else position_open
        current_monotonic = self._clock_now(now, monotonic_now)
        state = self.state(now, monotonic_now=current_monotonic)
        if open_position:
            self._last_reason = "BLOCKED_POSITION"
            return self._blocked(decision, "BLOCKED_POSITION", now, current_monotonic)
        if state.cooldown_active:
            self._last_reason = "BLOCKED_COOLDOWN"
            return self._blocked(decision, "BLOCKED_COOLDOWN", now, current_monotonic)
        if decision.side is DecisionSide.NONE:
            self._last_reason = "no_directional_signal"
            return decision, self.state(now, monotonic_now=current_monotonic)
        if self._context_key != key or self._thesis_id is None:
            self._thesis_sequence += 1
            self._thesis_id = f"thesis-{self._thesis_sequence}"
            self._context_key = key
            self._reentry_count = 0
            self._last_reason = "new_thesis" if self._side else "initial_eligibility"
        else:
            self._last_reason = "cooldown_elapsed_same_thesis"
        return decision, self.state(now, monotonic_now=current_monotonic)

    def on_open(
        self, timestamp: datetime, side: DecisionSide, snapshot: FeatureSnapshot, *,
        monotonic_now: float | None = None,
    ) -> LifecycleState:
        now = self._utc(timestamp)
        key = context_key(snapshot)
        if self._context_key == key and self._side == side:
            self._reentry_count += 1
        elif (
            self._thesis_id is None
            or self._context_key != key
            or self._side != side
        ):
            self._reentry_count = 0
            self._thesis_sequence += 1
            self._thesis_id = f"thesis-{self._thesis_sequence}"
            self._context_key = key
        self._open = True
        self._side = side
        self._last_reason = "accepted_thesis_open"
        return self.state(now, monotonic_now=monotonic_now)

    def mark_open(self, side: DecisionSide | None = None) -> None:
        """Restore lifecycle open state for a position found at startup."""
        self._open = True
        self._side = side
        self._last_reason = "restored_open_position"

    def invalidate(self) -> None:
        """End the current thesis identity without changing position state."""
        self._thesis_id = None
        self._context_key = None
        self._reentry_count = 0
        self._last_reason = "thesis_invalidated"

    def on_close(
        self, timestamp: datetime, *, monotonic_now: float | None = None
    ) -> LifecycleState:
        now = self._utc(timestamp)
        current_monotonic = self._clock_now(now, monotonic_now)
        self._open = False
        self._last_exit = now
        self._cooldown_started = now
        self._cooldown_until = now + timedelta(seconds=self.post_exit_cooldown_seconds)
        self._cooldown_deadline_monotonic = (
            current_monotonic + self.post_exit_cooldown_seconds
            if self.post_exit_cooldown_seconds > 0
            else None
        )
        self._last_reason = "post_exit_cooldown"
        return self.state(now, monotonic_now=current_monotonic)

    def restore_state(
        self,
        state: LifecycleState | Mapping[str, Any],
        now: datetime,
        *,
        monotonic_now: float | None = None,
    ) -> LifecycleState:
        """Restore persisted audit state without persisting a monotonic value."""
        values = state.to_dict() if isinstance(state, LifecycleState) else state
        self._last_exit = self._optional_utc(values.get("last_exit_timestamp_utc"))
        self._cooldown_started = self._optional_utc(values.get("cooldown_started_utc"))
        self._cooldown_until = self._optional_utc(values.get("cooldown_until_utc"))
        self._side = (
            DecisionSide(str(values["previous_trade_side"]))
            if values.get("previous_trade_side")
            else None
        )
        self._reentry_count = int(values.get("same_thesis_reentry_count", 0))
        self._thesis_id = values.get("current_thesis_id")
        self._context_key = values.get("current_context_key")
        self._last_reason = str(values.get("last_eligibility_reason", self._last_reason))
        now_utc = self._utc(now)
        current_monotonic = self._clock_now(now_utc, monotonic_now)
        if self._cooldown_until and self._cooldown_until > now_utc:
            remaining = (self._cooldown_until - now_utc).total_seconds()
            self._cooldown_deadline_monotonic = current_monotonic + remaining
        else:
            self._cooldown_until = None
            self._cooldown_started = None
            self._cooldown_deadline_monotonic = None
        return self.state(now_utc, monotonic_now=current_monotonic)

    @staticmethod
    def _utc(value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("lifecycle timestamps must be timezone-aware")
        return value.astimezone(timezone.utc)

    def _blocked(
        self, decision: Decision, reason: str, now: datetime, monotonic_now: float | None = None
    ) -> tuple[Decision, LifecycleState]:
        self._last_reason = reason
        return (
            Decision(
                timestamp_utc=now,
                side=DecisionSide.NONE,
                confidence=decision.confidence,
                reason_codes=(*decision.reason_codes, reason),
            ),
            self.state(now, monotonic_now=monotonic_now),
        )

    def _clock_now(self, timestamp: datetime, value: float | None) -> float:
        if value is not None:
            return float(value)
        if self.monotonic_clock is not None:
            return float(self.monotonic_clock())
        # Replay and direct callers use the event timeline as a deterministic
        # logical monotonic clock. LIVE injects time.monotonic explicitly.
        return timestamp.timestamp()

    @classmethod
    def _optional_utc(cls, value: Any) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return cls._utc(value)
        try:
            return cls._utc(datetime.fromisoformat(str(value)))
        except (TypeError, ValueError):
            return None
