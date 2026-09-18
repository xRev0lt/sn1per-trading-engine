"""Bounded historical MT5 acquisition into immutable daily market sessions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from ..adapters.mt5 import Mt5Adapter, Mt5Error
from .recorder import RecordingError, SessionExistsError, TickRecorder, tick_to_market_event


@dataclass(frozen=True, slots=True)
class HistoricalDayCoverage:
    symbol: str
    date_utc: date
    tick_count: int
    first_timestamp_utc: datetime | None
    last_timestamp_utc: datetime | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class HistoricalAcquisition:
    symbol: str
    date_utc: date
    status: str
    tick_count: int
    path: Path | None = None
    error: str | None = None


def _day_start(value: date) -> datetime:
    return datetime.combine(value, time.min, tzinfo=timezone.utc)


def dates_between(start: date, end: date) -> tuple[date, ...]:
    if end < start:
        raise ValueError("historical end date must not precede start date")
    return tuple(start + timedelta(days=offset) for offset in range((end - start).days + 1))


def _read_day(adapter: Mt5Adapter, symbol: str, day: date) -> tuple:
    start = _day_start(day)
    end = start + timedelta(days=1) - timedelta(milliseconds=1)
    return adapter.read_historical_ticks(symbol, start, end)


def discover_historical_coverage(
    adapter: Mt5Adapter,
    symbols: tuple[str, ...],
    start: date,
    end: date,
) -> tuple[HistoricalDayCoverage, ...]:
    """Probe each discovered contract/date without writing market data."""
    reports: list[HistoricalDayCoverage] = []
    for symbol in sorted(set(symbols)):
        for day in dates_between(start, end):
            try:
                ticks = _read_day(adapter, symbol, day)
            except (Mt5Error, OSError, ValueError) as exc:
                reports.append(HistoricalDayCoverage(symbol, day, 0, None, None, str(exc)))
                continue
            reports.append(
                HistoricalDayCoverage(
                    symbol,
                    day,
                    len(ticks),
                    ticks[0].timestamp_utc if ticks else None,
                    ticks[-1].timestamp_utc if ticks else None,
                )
            )
    return tuple(reports)


def acquire_historical_sessions(
    adapter: Mt5Adapter,
    symbols: tuple[str, ...],
    start: date,
    end: date,
    recorder: TickRecorder,
    *,
    max_ticks_per_session: int | None = None,
) -> tuple[HistoricalAcquisition, ...]:
    """Acquire real ticks into one immutable session per contract and UTC date."""
    if max_ticks_per_session is not None and max_ticks_per_session <= 0:
        raise ValueError("max ticks per session must be positive")
    results: list[HistoricalAcquisition] = []
    for symbol in sorted(set(symbols)):
        for day in dates_between(start, end):
            try:
                ticks = _read_day(adapter, symbol, day)
            except (Mt5Error, OSError, ValueError) as exc:
                results.append(HistoricalAcquisition(symbol, day, "ERROR", 0, error=str(exc)))
                continue
            events = [
                tick_to_market_event(tick, sequence)
                for sequence, tick in enumerate(ticks)
                if tick.timestamp_utc.date() == day
            ]
            if max_ticks_per_session is not None:
                events = events[:max_ticks_per_session]
            if not events:
                results.append(HistoricalAcquisition(symbol, day, "EMPTY", 0))
                continue
            session_id = f"historical-{symbol}-{day:%Y%m%d}"
            try:
                metadata = recorder.record(events, symbol=symbol, session_id=session_id)
            except SessionExistsError:
                results.append(HistoricalAcquisition(symbol, day, "EXISTS", len(events)))
            except RecordingError as exc:
                results.append(HistoricalAcquisition(symbol, day, "ERROR", 0, error=str(exc)))
            else:
                results.append(
                    HistoricalAcquisition(
                        symbol, day, "ACQUIRED", metadata.tick_count, metadata.path
                    )
                )
    return tuple(results)
