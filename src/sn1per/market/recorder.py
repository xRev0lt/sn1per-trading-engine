"""Immutable raw tick recording to local Parquet session files."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import polars as pl

from ..adapters.mt5 import Mt5Tick
from ..domain import MarketEvent


class RecordingError(ValueError):
    """Raised when raw market data cannot be safely recorded."""


class SessionExistsError(RecordingError):
    """Raised instead of overwriting a completed session file."""


@dataclass(frozen=True, slots=True)
class RecordingMetadata:
    session_id: str
    symbol: str
    path: Path
    tick_count: int
    first_timestamp_utc: datetime
    last_timestamp_utc: datetime
    interrupted: bool = False
    origin: str | None = None


def tick_to_market_event(tick: Mt5Tick, source_sequence: int) -> MarketEvent:
    """Normalize one adapter tick into the dependency-free market contract."""
    if tick.timestamp_utc.tzinfo is None:
        raise RecordingError("MT5 tick timestamp must be timezone-aware")
    flags = set({f"mt5_flags:{tick.flags}"}) if tick.flags else set()
    flags.update(tick.session_quality_flags)
    return MarketEvent(
        timestamp_utc=tick.timestamp_utc.astimezone(timezone.utc),
        bid=tick.bid,
        ask=tick.ask,
        last=tick.last,
        volume=tick.volume,
        flags=frozenset(flags),
        source_sequence=source_sequence,
        symbol_context=tick.symbol,
        session_open_utc=(
            tick.session_open_utc.astimezone(timezone.utc)
            if tick.session_open_utc is not None
            else None
        ),
        session_close_utc=(
            tick.session_close_utc.astimezone(timezone.utc)
            if tick.session_close_utc is not None
            else None
        ),
        session_id=tick.session_id,
        session_source=tick.session_source,
        session_provenance=tick.session_provenance,
        session_quality_flags=tick.session_quality_flags,
        broker_session_open_utc=tick.session_open_utc,
        broker_session_close_utc=tick.session_close_utc,
        broker_session_id=tick.session_id,
        broker_session_source=tick.session_source,
        broker_session_provenance=tick.session_provenance,
    )


_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9$@._-]+$")


def _safe_component(value: str, field: str) -> str:
    if not value or not _SAFE_COMPONENT.fullmatch(value):
        raise RecordingError(f"{field} contains unsupported path characters")
    return value


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise RecordingError("market event timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


class TickRecorder:
    """Collect and atomically commit one immutable raw tick session."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)

    def record(
        self,
        events: Iterable[MarketEvent],
        *,
        symbol: str,
        session_id: str | None = None,
        interrupted: bool = False,
        origin: str | None = None,
    ) -> RecordingMetadata:
        normalized_symbol = _safe_component(symbol, "symbol")
        if origin not in (None, "REAL", "SYNTHETIC"):
            raise RecordingError("origin must be REAL or SYNTHETIC")
        collected = list(events)
        if not collected:
            raise RecordingError("cannot record an empty tick session")

        timestamps: list[datetime] = []
        previous: datetime | None = None
        session_context = {
            "open": None,
            "close": None,
        }
        for sequence, event in enumerate(collected):
            timestamp = _utc(event.timestamp_utc)
            if event.symbol_context and event.symbol_context != symbol:
                raise RecordingError("event symbol does not match recording symbol")
            if previous is not None and timestamp < previous:
                raise RecordingError("tick timestamps are not chronological")
            timestamps.append(timestamp)
            previous = timestamp
            if event.session_open_utc is not None or event.session_close_utc is not None:
                if event.session_open_utc is None or event.session_close_utc is None:
                    raise RecordingError("session open and close must be provided together")
                opened = _utc(event.session_open_utc)
                closed = _utc(event.session_close_utc)
                if session_context["open"] is None:
                    session_context = {"open": opened, "close": closed}
                elif session_context != {"open": opened, "close": closed}:
                    raise RecordingError("session context must be constant within a recording")
        for sequence, event in enumerate(collected):
            if event.source_sequence is not None and event.source_sequence != sequence:
                raise RecordingError("source sequences must be contiguous from zero")

        first_timestamp = timestamps[0]
        final_session_id = session_id or f"session-{first_timestamp.strftime('%Y%m%dT%H%M%S%fZ')}"
        _safe_component(final_session_id, "session_id")
        destination = (
            self.data_dir
            / "raw"
            / "ticks"
            / first_timestamp.strftime("%Y/%m/%d")
            / normalized_symbol
            / f"{final_session_id}.parquet"
        )
        if destination.exists():
            raise SessionExistsError(f"session already exists: {destination}")

        rows = {
            "timestamp_utc": timestamps,
            "session_id": [final_session_id] * len(collected),
            "symbol": [symbol] * len(collected),
            "bid": [event.bid for event in collected],
            "ask": [event.ask for event in collected],
            "last": [event.last for event in collected],
            "volume": [event.volume for event in collected],
            "flags": [
                json.dumps(sorted(event.flags), separators=(",", ":")) for event in collected
            ],
            "source_sequence": [event.source_sequence for event in collected],
        }
        if origin is not None:
            rows["origin"] = [origin] * len(collected)
        has_session_metadata = any(
            event.session_open_utc is not None
            or event.session_close_utc is not None
            or event.session_id is not None
            or event.session_source is not None
            or event.session_provenance is not None
            or event.session_quality_flags
            for event in collected
        )
        if has_session_metadata:
            rows["session_context_id"] = [event.session_id for event in collected]
            rows["session_source"] = [event.session_source for event in collected]
            rows["session_provenance"] = [event.session_provenance for event in collected]
            rows["session_quality_flags"] = [
                json.dumps(sorted(event.session_quality_flags), separators=(",", ":"))
                for event in collected
            ]
            rows["broker_session_open_utc"] = [event.broker_session_open_utc for event in collected]
            rows["broker_session_close_utc"] = [
                event.broker_session_close_utc for event in collected
            ]
            rows["broker_session_id"] = [event.broker_session_id for event in collected]
            rows["broker_session_source"] = [event.broker_session_source for event in collected]
            rows["broker_session_provenance"] = [
                event.broker_session_provenance for event in collected
            ]
        has_market_metadata = any(
            event.market_session_open_utc is not None
            or event.market_session_close_utc is not None
            or event.market_session_id is not None
            for event in collected
        )
        if has_market_metadata:
            rows["market_session_open_utc"] = [event.market_session_open_utc for event in collected]
            rows["market_session_close_utc"] = [
                event.market_session_close_utc for event in collected
            ]
            rows["market_session_id"] = [event.market_session_id for event in collected]
            rows["market_session_source"] = [event.market_session_source for event in collected]
            rows["market_session_provenance"] = [
                event.market_session_provenance for event in collected
            ]
        if session_context["open"] is not None:
            rows["session_open_utc"] = [session_context["open"]] * len(collected)
            rows["session_close_utc"] = [session_context["close"]] * len(collected)
        frame = pl.DataFrame(rows).with_columns(
            pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")),
            pl.col("source_sequence").cast(pl.Int64),
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            frame.write_parquet(temporary)
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise SessionExistsError(f"session already exists: {destination}") from exc
            temporary.unlink()
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

        return RecordingMetadata(
            session_id=final_session_id,
            symbol=symbol,
            path=destination,
            tick_count=frame.height,
            first_timestamp_utc=timestamps[0],
            last_timestamp_utc=timestamps[-1],
            interrupted=interrupted,
            origin=origin,
        )
