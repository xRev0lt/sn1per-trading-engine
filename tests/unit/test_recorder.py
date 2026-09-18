from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from sn1per.adapters.mt5 import Mt5Tick
from sn1per.market.recorder import (
    RecordingError,
    SessionExistsError,
    TickRecorder,
    tick_to_market_event,
)


def _events() -> list:
    start = datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc)
    return [
        tick_to_market_event(
            Mt5Tick("WING27", start, 100, 105, 103, 2, flags=1),
            0,
        ),
        tick_to_market_event(
            Mt5Tick("WING27", start + timedelta(milliseconds=10), 101, 106, 104, 3),
            1,
        ),
    ]


def test_tick_recorder_writes_readable_immutable_session(tmp_path: Path) -> None:
    metadata = TickRecorder(tmp_path).record(
        _events(), symbol="WING27", session_id="session-test", interrupted=True
    )

    frame = pl.read_parquet(metadata.path)
    assert metadata.path == tmp_path / "raw/ticks/2026/08/31/WING27/session-test.parquet"
    assert metadata.tick_count == frame.height == 2
    assert metadata.first_timestamp_utc == frame["timestamp_utc"][0]
    assert metadata.last_timestamp_utc == frame["timestamp_utc"][1]
    assert frame.columns == [
        "timestamp_utc",
        "session_id",
        "symbol",
        "bid",
        "ask",
        "last",
        "volume",
        "flags",
        "source_sequence",
    ]
    assert frame["timestamp_utc"].to_list() == sorted(frame["timestamp_utc"].to_list())
    assert frame["flags"].to_list() == ['["mt5_flags:1"]', "[]"]

    with pytest.raises(SessionExistsError):
        TickRecorder(tmp_path).record(_events(), symbol="WING27", session_id="session-test")


def test_tick_recorder_rejects_non_chronological_events_without_output(tmp_path: Path) -> None:
    events = _events()
    events.reverse()

    with pytest.raises(RecordingError, match="not chronological"):
        TickRecorder(tmp_path).record(events, symbol="WING27", session_id="out-of-order")

    assert not list(tmp_path.rglob("*.parquet"))


def test_tick_normalization_preserves_market_fields() -> None:
    timestamp = datetime(2026, 8, 31, tzinfo=timezone.utc)
    event = tick_to_market_event(Mt5Tick("WING27", timestamp, 1, 2, 1.5, 4, flags=3), 7)

    assert event.timestamp_utc == timestamp
    assert event.bid == 1
    assert event.ask == 2
    assert event.last == 1.5
    assert event.volume == 4
    assert event.flags == frozenset({"mt5_flags:3"})
    assert event.source_sequence == 7
    assert event.symbol_context == "WING27"
