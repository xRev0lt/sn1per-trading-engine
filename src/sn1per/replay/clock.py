"""Wall-clock pacing isolated from historical market and feature processing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable


class ReplaySpeedError(ValueError):
    """Raised when a replay speed is not supported."""


@dataclass(frozen=True, slots=True)
class ReplaySpeed:
    """A replay speed, where ``None`` means MAX/no wall-clock waiting."""

    label: str
    multiplier: float | None

    @classmethod
    def parse(cls, value: str) -> "ReplaySpeed":
        normalized = value.strip().upper()
        if normalized == "MAX":
            return cls(label="MAX", multiplier=None)
        if normalized.endswith("X"):
            normalized = normalized[:-1]
        try:
            multiplier = float(normalized)
        except ValueError as exc:
            raise ReplaySpeedError("speed must be 1x, a positive multiplier, or MAX") from exc
        if multiplier <= 0:
            raise ReplaySpeedError("speed multiplier must be positive")
        label = "1x" if multiplier == 1 else f"{multiplier:g}x"
        return cls(label=label, multiplier=multiplier)


class ReplayClock:
    """Pace event timestamps without changing the event processing semantics."""

    def __init__(self, speed: ReplaySpeed, sleep: Callable[[float], None] = time.sleep) -> None:
        self.speed = speed
        self._sleep = sleep

    def advance(self, previous: datetime | None, current: datetime) -> None:
        if previous is None or self.speed.multiplier is None:
            return
        elapsed = (current - previous).total_seconds()
        if elapsed < 0:
            raise ReplaySpeedError("replay timestamps must be chronological")
        if elapsed > 0:
            self._sleep(elapsed / self.speed.multiplier)
