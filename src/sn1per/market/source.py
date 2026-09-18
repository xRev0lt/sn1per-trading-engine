"""Immutable raw market sources shared by offline processing and replay."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator

import polars as pl

from ..domain import MarketEvent


class MarketSourceError(ValueError):
    """Raised when a raw market session is invalid or unreadable."""


RAW_TICK_COLUMNS = (
    "timestamp_utc",
    "symbol",
    "bid",
    "ask",
    "last",
    "volume",
    "flags",
    "source_sequence",
)


def _number(value: object) -> float:
    return math.nan if value is None else float(value)


def recorded_events(path: str | Path, limit: int | None = None) -> Iterator[MarketEvent]:
    """Read a T2 Parquet session in stored order, validating its raw contract."""
    if limit is not None and limit <= 0:
        raise MarketSourceError("limit must be positive")
    try:
        frame = pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise MarketSourceError(f"could not read recorded session: {path}") from exc
    missing = [column for column in RAW_TICK_COLUMNS if column not in frame.columns]
    if missing:
        raise MarketSourceError(f"recorded session is missing columns: {', '.join(missing)}")
    rows = (
        frame.head(limit).iter_rows(named=True)
        if limit is not None
        else frame.iter_rows(named=True)
    )
    previous_timestamp = None
    expected_sequence = 0
    expected_symbol: str | None = None
    session_context: tuple[object, object] | None = None
    for row in rows:
        timestamp = row["timestamp_utc"]
        if timestamp.tzinfo is None:
            raise MarketSourceError("recorded timestamps must be timezone-aware UTC values")
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise MarketSourceError("recorded timestamps are not chronological")
        source_sequence = row["source_sequence"]
        if source_sequence is not None and source_sequence != expected_sequence:
            raise MarketSourceError("recorded source sequence is not contiguous")
        symbol = str(row["symbol"])
        if expected_symbol is None:
            expected_symbol = symbol
        elif symbol != expected_symbol:
            raise MarketSourceError("recorded session contains multiple symbols")
        opened = row.get("session_open_utc")
        closed = row.get("session_close_utc")
        if (opened is None) != (closed is None):
            raise MarketSourceError("recorded session context must include open and close")
        if opened is not None:
            if opened.tzinfo is None or closed.tzinfo is None or closed <= opened:
                raise MarketSourceError("recorded session context is invalid")
            current_context = (opened, closed)
            if session_context is None:
                session_context = current_context
            elif session_context != current_context:
                raise MarketSourceError("recorded session context changes within a session")
        try:
            flags = frozenset(json.loads(row["flags"] or "[]"))
            quality_flags = frozenset(json.loads(row.get("session_quality_flags") or "[]"))
        except (TypeError, json.JSONDecodeError) as exc:
            raise MarketSourceError("recorded flags are not valid JSON") from exc
        yield MarketEvent(
            timestamp_utc=timestamp,
            bid=_number(row["bid"]),
            ask=_number(row["ask"]),
            last=_number(row["last"]),
            volume=_number(row["volume"]),
            flags=flags,
            source_sequence=source_sequence,
            symbol_context=symbol,
            session_open_utc=row.get("session_open_utc"),
            session_close_utc=row.get("session_close_utc"),
            session_id=row.get("session_context_id"),
            session_source=row.get("session_source"),
            session_provenance=row.get("session_provenance"),
            session_quality_flags=quality_flags,
            broker_session_open_utc=row.get("broker_session_open_utc"),
            broker_session_close_utc=row.get("broker_session_close_utc"),
            broker_session_id=row.get("broker_session_id"),
            broker_session_source=row.get("broker_session_source"),
            broker_session_provenance=row.get("broker_session_provenance"),
            market_session_open_utc=row.get("market_session_open_utc"),
            market_session_close_utc=row.get("market_session_close_utc"),
            market_session_id=row.get("market_session_id"),
            market_session_source=row.get("market_session_source"),
            market_session_provenance=row.get("market_session_provenance"),
        )
        previous_timestamp = timestamp
        expected_sequence += 1
