"""Immutable Parquet source for historical replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..domain import MarketEvent
from ..market.source import MarketSourceError, recorded_events


class ReplaySourceError(ValueError):
    """Raised when a replay session cannot be read as a valid raw stream."""


@dataclass(frozen=True, slots=True)
class ParquetReplaySource:
    path: Path

    def __init__(self, path: str | Path) -> None:
        object.__setattr__(self, "path", Path(path))

    def events(self, limit: int | None = None) -> Iterator[MarketEvent]:
        try:
            yield from recorded_events(self.path, limit)
        except MarketSourceError as exc:
            raise ReplaySourceError(str(exc)) from exc
