from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from sn1per.cli import app
from sn1per.domain import MarketEvent
from sn1per.market.recorder import TickRecorder
from sn1per.replay import ParquetReplaySource, ReplayClock, ReplaySpeed, replay_session
from sn1per.replay.source import ReplaySourceError


def _session(tmp_path: Path, count: int = 20) -> Path:
    start = datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc)
    events = [
        MarketEvent(
            timestamp_utc=start + timedelta(seconds=index),
            bid=99 + index,
            ask=101 + index,
            last=100 + index,
            volume=10 + index,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(count)
    ]
    return TickRecorder(tmp_path).record(
        events, symbol="WING27", session_id="replay-test"
    ).path


def test_source_preserves_event_contract_order_and_sequence(tmp_path: Path) -> None:
    path = _session(tmp_path, 3)

    events = list(ParquetReplaySource(path).events())

    assert all(isinstance(event, MarketEvent) for event in events)
    assert [event.source_sequence for event in events] == [0, 1, 2]
    assert [event.timestamp_utc for event in events] == sorted(
        event.timestamp_utc for event in events
    )


def test_clock_speeds_and_max_wait_behavior() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(seconds=2)
    max_sleeps: list[float] = []
    one_x_sleeps: list[float] = []
    fast_sleeps: list[float] = []

    ReplayClock(ReplaySpeed.parse("MAX"), max_sleeps.append).advance(start, end)
    ReplayClock(ReplaySpeed.parse("1x"), one_x_sleeps.append).advance(start, end)
    ReplayClock(ReplaySpeed.parse("10x"), fast_sleeps.append).advance(start, end)

    assert max_sleeps == []
    assert one_x_sleeps == [2]
    assert fast_sleeps == [0.2]


def test_replay_is_deterministic_and_does_not_modify_raw_source(tmp_path: Path) -> None:
    path = _session(tmp_path, 60)
    before = path.read_bytes()
    sleeps: list[float] = []

    first = replay_session(
        path,
        speed="MAX",
        clock=ReplayClock(ReplaySpeed.parse("MAX"), sleeps.append),
    )
    second = replay_session(path, speed="MAX")

    assert first.snapshots == second.snapshots
    assert first.event_count == first.snapshot_count == 60
    assert first.first_timestamp_utc.isoformat() == "2026-08-31T12:00:00+00:00"
    assert first.last_timestamp_utc.isoformat() == "2026-08-31T12:00:59+00:00"
    assert sleeps == []
    assert path.read_bytes() == before


def test_out_of_order_source_fails_without_repair(tmp_path: Path) -> None:
    path = _session(tmp_path, 3)
    frame = pl.read_parquet(path)
    bad_path = tmp_path / "out-of-order.parquet"
    frame[[2, 1, 0]].write_parquet(bad_path)

    with pytest.raises(ReplaySourceError, match="chronological|contiguous"):
        list(ParquetReplaySource(bad_path).events())


def test_replay_cli_reports_deterministic_statistics(tmp_path: Path) -> None:
    path = _session(tmp_path, 12)

    result = CliRunner().invoke(app, ["replay", str(path), "--speed", "MAX"])

    assert result.exit_code == 0
    assert '"event_count": 12' in result.stdout
    assert '"speed": "MAX"' in result.stdout
