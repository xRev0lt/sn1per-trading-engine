from datetime import datetime, timedelta, timezone

import polars as pl

from sn1per.adapters.mt5 import Mt5Tick, SessionContextResolution
from sn1per.features.schema import V1_FEATURE_SCHEMA_VERSION
from sn1per.market.recorder import TickRecorder, tick_to_market_event
from sn1per.replay.runner import replay_session


def test_live_context_survives_recording_and_replay(tmp_path) -> None:
    opened = datetime(2026, 9, 3, 12, tzinfo=timezone.utc)
    closed = opened + timedelta(hours=6)
    resolution = SessionContextResolution(
        "b3-WINV26-20260903",
        opened,
        closed,
        "b3-session-feed",
        "official-export:2026-09-03",
    )
    ticks = [
        Mt5Tick(
            "WINV26",
            opened + timedelta(seconds=index),
            100 + index,
            105 + index,
            102.5 + index,
            1,
            session_open_utc=resolution.session_open_utc,
            session_close_utc=resolution.session_close_utc,
            session_id=resolution.session_id,
            session_source=resolution.source,
            session_provenance=resolution.provenance,
        )
        for index in range(60)
    ]
    events = tuple(tick_to_market_event(tick, index) for index, tick in enumerate(ticks))
    metadata = TickRecorder(tmp_path).record(events, symbol="WINV26", session_id="live-test")
    frame = pl.read_parquet(metadata.path)
    replay = replay_session(metadata.path, schema_version=V1_FEATURE_SCHEMA_VERSION)

    assert frame["session_context_id"].unique().to_list() == [resolution.session_id]
    assert frame["session_source"].unique().to_list() == [resolution.source]
    assert replay.events[0].session_id == resolution.session_id
    assert replay.events[-1].session_close_utc == closed
    assert replay.snapshots[0].numeric_features["normalized_session_progress"] == 0.0
    assert replay.snapshots[-1].numeric_features["normalized_session_progress"] > 0.0
    assert replay.snapshots[0].feature_schema_version == V1_FEATURE_SCHEMA_VERSION
