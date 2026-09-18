"""Causal session context and trailing same-time activity baselines."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import median
from typing import Iterable


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Authoritative UTC boundaries for one exchange/runtime trading session."""

    open_utc: datetime
    close_utc: datetime
    source: str = "exchange"

    def __post_init__(self) -> None:
        for value, name in ((self.open_utc, "open_utc"), (self.close_utc, "close_utc")):
            if value.tzinfo is None:
                raise ValueError(f"session {name} must be timezone-aware")
        if self.close_utc.astimezone(timezone.utc) <= self.open_utc.astimezone(timezone.utc):
            raise ValueError("session close must be after session open")
        if not self.source.strip():
            raise ValueError("session context source must not be empty")

    @property
    def duration_seconds(self) -> float:
        return (
            self.close_utc.astimezone(timezone.utc)
            - self.open_utc.astimezone(timezone.utc)
        ).total_seconds()

    def progress(self, timestamp_utc: datetime) -> tuple[float, float, float]:
        """Return causal minutes since open, minutes to close, and clamped progress."""
        if timestamp_utc.tzinfo is None:
            raise ValueError("session timestamp must be timezone-aware")
        timestamp = timestamp_utc.astimezone(timezone.utc)
        opened = self.open_utc.astimezone(timezone.utc)
        closed = self.close_utc.astimezone(timezone.utc)
        elapsed = (timestamp - opened).total_seconds()
        remaining = (closed - timestamp).total_seconds()
        normalized = min(1.0, max(0.0, elapsed / self.duration_seconds))
        return max(0.0, elapsed / 60), max(0.0, remaining / 60), normalized


@dataclass(slots=True)
class TimeBaseline:
    """Trailing per-time-bucket statistics from completed sessions only."""

    bucket_minutes: int = 15
    max_sessions: int = 32
    _history: dict[int, dict[str, deque[float]]] = field(default_factory=dict)
    _current: dict[int, dict[str, list[float]]] = field(default_factory=lambda: defaultdict(dict))
    _session_id: str | None = None

    METRICS = (
        "tick_rate",
        "volume",
        "volatility",
        "range",
        "spread",
    )

    def __post_init__(self) -> None:
        if self.bucket_minutes <= 0 or 60 % self.bucket_minutes != 0:
            raise ValueError("baseline bucket_minutes must be a positive divisor of 60")
        if self.max_sessions <= 0:
            raise ValueError("baseline max_sessions must be positive")

    def begin_session(self, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("baseline session_id must not be empty")
        if self._session_id is not None:
            raise ValueError("a baseline session is already active")
        self._session_id = session_id
        self._current = defaultdict(dict)

    @property
    def session_active(self) -> bool:
        return self._session_id is not None

    def finish_session(self) -> None:
        if self._session_id is None:
            return
        for bucket, metrics in self._current.items():
            for name, values in metrics.items():
                if values:
                    history = self._history.setdefault(
                        bucket, {metric: deque(maxlen=self.max_sessions) for metric in self.METRICS}
                    )
                    history[name].append(float(median(values)))
        self._current = defaultdict(dict)
        self._session_id = None

    def ratio(
        self,
        timestamp_utc: datetime,
        metric: str,
        value: float,
        *,
        session_context: SessionContext | None = None,
    ) -> float:
        """Return value / prior same-progress median, or neutral during warmup."""
        if metric not in self.METRICS:
            raise ValueError(f"unsupported baseline metric: {metric}")
        if not math.isfinite(value) or value < 0:
            return 1.0
        bucket = self._bucket(timestamp_utc, session_context)
        if bucket is None:
            return 1.0
        history = self._history.get(bucket, {}).get(metric)
        if not history:
            return 1.0
        reference = median(history)
        return value / reference if reference > 0 else 1.0

    def observe(
        self,
        timestamp_utc: datetime,
        values: dict[str, float],
        *,
        session_context: SessionContext | None = None,
    ) -> None:
        """Accumulate current-session values after their ratios were computed."""
        if self._session_id is None:
            raise ValueError("begin_session must be called before observe")
        bucket = self._bucket(timestamp_utc, session_context)
        if bucket is None:
            return
        metrics = self._current[bucket]
        for name, value in values.items():
            if name in self.METRICS and math.isfinite(value) and value >= 0:
                metrics.setdefault(name, []).append(float(value))

    def history_snapshot(self) -> dict[int, dict[str, tuple[float, ...]]]:
        return {
            bucket: {name: tuple(values) for name, values in metrics.items()}
            for bucket, metrics in self._history.items()
        }

    def seed(
        self,
        samples: Iterable[tuple[datetime, dict[str, float]]],
        *,
        session_context: SessionContext | None = None,
    ) -> None:
        """Seed prior-session samples; callers must provide chronologically prior data."""
        if self._session_id is not None:
            raise ValueError("cannot seed an active baseline session")
        for timestamp, values in samples:
            bucket = self._bucket(timestamp, session_context)
            if bucket is None:
                continue
            history = self._history.setdefault(
                bucket, {metric: deque(maxlen=self.max_sessions) for metric in self.METRICS}
            )
            for name, value in values.items():
                if name in self.METRICS and math.isfinite(value) and value >= 0:
                    history[name].append(float(value))

    def _bucket(
        self,
        timestamp_utc: datetime,
        session_context: SessionContext | None,
    ) -> int | None:
        if timestamp_utc.tzinfo is None:
            raise ValueError("baseline timestamps must be timezone-aware")
        if session_context is None:
            return None
        _, _, progress = session_context.progress(timestamp_utc)
        bucket_count = 1440 // self.bucket_minutes
        return min(bucket_count - 1, int(progress * bucket_count))
