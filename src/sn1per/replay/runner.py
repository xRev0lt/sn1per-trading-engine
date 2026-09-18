"""Replay runner that composes the raw source, clock, and existing FeatureEngine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..domain import FeatureSnapshot, MarketEvent
from ..features import FeatureEngine, SessionContext, TimeBaseline
from ..market.calendar import B3WinTradingCalendar, apply_market_session
from .clock import ReplayClock, ReplaySpeed
from .source import ParquetReplaySource


@dataclass(frozen=True, slots=True)
class ReplayResult:
    path: Path
    speed: str
    event_count: int
    snapshot_count: int
    first_timestamp_utc: datetime
    last_timestamp_utc: datetime
    events: tuple[MarketEvent, ...]
    snapshots: tuple[FeatureSnapshot, ...]


def replay_session(
    path: str | Path,
    *,
    speed: str | ReplaySpeed = "MAX",
    clock: ReplayClock | None = None,
    limit: int | None = None,
    schema_version: str = "features-v0",
    session_context: SessionContext | None = None,
    time_baseline: TimeBaseline | None = None,
    session_id: str | None = None,
    market_calendar: B3WinTradingCalendar | None = None,
) -> ReplayResult:
    """Replay one immutable session through the same FeatureEngine as live code."""
    replay_speed = ReplaySpeed.parse(speed) if isinstance(speed, str) else speed
    replay_clock = clock or ReplayClock(replay_speed)
    engine: FeatureEngine | None = None
    events: list[MarketEvent] = []
    snapshots: list[FeatureSnapshot] = []
    previous_timestamp: datetime | None = None
    for event in ParquetReplaySource(path).events(limit):
        if market_calendar is not None:
            resolution = market_calendar.resolve(event.symbol_context or "", event.timestamp_utc)
            if resolution is None:
                raise ValueError("recorded event has no official market trading session")
            event = apply_market_session(event, resolution)
        if engine is None:
            effective_context = session_context
            if effective_context is None and event.session_open_utc and event.session_close_utc:
                effective_context = SessionContext(
                    event.session_open_utc, event.session_close_utc, source="persisted"
                )
            engine = FeatureEngine(
                schema_version,
                session_context=effective_context,
                time_baseline=time_baseline,
                session_id=session_id,
            )
        replay_clock.advance(previous_timestamp, event.timestamp_utc)
        events.append(event)
        snapshots.append(engine.update(event))
        previous_timestamp = event.timestamp_utc
    if not snapshots:
        raise ValueError("replay session contains no events")
    if engine is not None:
        engine.finish_session()
    return ReplayResult(
        path=Path(path),
        speed=replay_speed.label,
        event_count=len(snapshots),
        snapshot_count=len(snapshots),
        first_timestamp_utc=snapshots[0].timestamp_utc,
        last_timestamp_utc=snapshots[-1].timestamp_utc,
        events=tuple(events),
        snapshots=tuple(snapshots),
    )
