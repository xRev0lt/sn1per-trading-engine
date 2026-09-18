from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from sn1per.cli import app
from sn1per.domain import MarketEvent
from sn1per.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    V1_FEATURE_NAMES,
    V1_FEATURE_SCHEMA_VERSION,
    FeatureEngine,
)
from sn1per.features.engine import FeatureEngineError
from sn1per.features.offline import process_recorded_session
from sn1per.market.recorder import TickRecorder


def _events(count: int = 60, *, constant: bool = False) -> list[MarketEvent]:
    start = datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc)
    return [
        MarketEvent(
            timestamp_utc=start + timedelta(seconds=index),
            bid=99 + index if not constant else 99,
            ask=101 + index if not constant else 101,
            last=100 + index if not constant else 100,
            volume=10 + index,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(count)
    ]


def _snapshots(events: list[MarketEvent]) -> list:
    engine = FeatureEngine()
    return [engine.update(event) for event in events]


def test_ema_and_vwap_match_reference_values() -> None:
    events = _events(50)
    snapshots = _snapshots(events)
    ninth = snapshots[8].numeric_features
    twentieth = snapshots[19].numeric_features
    fiftieth = snapshots[49].numeric_features

    assert ninth["ema_9"] == pytest.approx(sum(range(100, 109)) / 9)
    assert twentieth["ema_20"] == pytest.approx(sum(range(100, 120)) / 20)
    assert fiftieth["ema_50"] == pytest.approx(sum(range(100, 150)) / 50)
    expected_vwap = sum((100 + i) * (10 + i) for i in range(50)) / sum(
        10 + i for i in range(50)
    )
    assert fiftieth["session_vwap"] == pytest.approx(expected_vwap)


def test_all_feature_groups_warm_up_without_non_finite_values() -> None:
    snapshots = _snapshots(_events())
    early = snapshots[0]
    mature = snapshots[-1]

    assert "warmup:ema_50" in early.quality_flags
    assert "ema_50" not in early.numeric_features
    assert set(mature.numeric_features) == set(FEATURE_NAMES)
    assert all(
        value == value and abs(value) != float("inf")
        for value in mature.numeric_features.values()
    )
    assert mature.feature_schema_version == FEATURE_SCHEMA_VERSION


def test_causality_and_determinism_hold_for_prefixes() -> None:
    events = _events()
    changed_future = events[:30] + [
        event.__class__(
            timestamp_utc=event.timestamp_utc,
            bid=10_000,
            ask=10_001,
            last=10_000.5,
            volume=1,
            source_sequence=event.source_sequence,
            symbol_context=event.symbol_context,
        )
        for event in events[30:]
    ]

    first_run = _snapshots(events)
    second_run = _snapshots(events)
    changed_run = _snapshots(changed_future)

    assert first_run == second_run
    assert first_run[:30] == changed_run[:30]


def test_state_remains_bounded_and_out_of_order_events_are_rejected() -> None:
    engine = FeatureEngine()
    for event in _events(1000):
        engine.update(event)

    assert engine.rolling_state_lengths == {
        "prices": 50,
        "returns": 10,
        "vwap_history": 5,
        "volumes": 20,
        "ticks": 10,
    }
    with pytest.raises(FeatureEngineError, match="chronological"):
        engine.update(_events(1)[0])


def test_unchanged_ticks_are_safe_and_missing_spread_is_flagged() -> None:
    snapshots = _snapshots(_events(10, constant=True))
    mature = snapshots[-1]
    assert mature.numeric_features["tick_imbalance_10"] == 0
    assert mature.numeric_features["tick_velocity_10"] == 0

    missing_spread = MarketEvent(
        timestamp_utc=datetime(2026, 8, 31, tzinfo=timezone.utc),
        bid=float("nan"),
        ask=float("nan"),
        last=100,
        volume=1,
        symbol_context="WING27",
    )
    snapshot = FeatureEngine().update(missing_spread)
    assert "spread" not in snapshot.numeric_features
    assert "missing:spread" in snapshot.quality_flags


def test_offline_processing_double_run_matches_t2_parquet(tmp_path: Path) -> None:
    events = _events(60)
    metadata = TickRecorder(tmp_path).record(events, symbol="WING27", session_id="feature-test")

    first = process_recorded_session(metadata.path)
    second = process_recorded_session(metadata.path)

    assert first.snapshots == second.snapshots
    assert len(first.snapshots) == 60
    assert first.first_timestamp_utc == events[0].timestamp_utc
    assert first.last_timestamp_utc == events[-1].timestamp_utc
    assert pl.read_parquet(metadata.path).height == len(first.snapshots)

    result = CliRunner().invoke(app, ["features-diagnostic", str(metadata.path)])
    assert result.exit_code == 0
    assert '"snapshot_count": 60' in result.stdout


def test_v1_uses_stationary_candle_features_and_is_causal() -> None:
    events = _events(80)
    engine = FeatureEngine(V1_FEATURE_SCHEMA_VERSION)
    snapshots = [engine.update(event) for event in events]
    mature = snapshots[-1]

    assert mature.feature_schema_version == V1_FEATURE_SCHEMA_VERSION
    assert set(mature.numeric_features) == set(V1_FEATURE_NAMES)
    assert not {"ema_9", "ema_20", "ema_50", "session_vwap"} & set(
        mature.numeric_features
    )
    assert mature.numeric_features["ema_ordering"] == 1
    assert mature.numeric_features["candle_direction"] == 1
    assert mature.numeric_features["body_range_ratio"] == pytest.approx(1)

    changed_future = events[:40] + [
        event.__class__(
            timestamp_utc=event.timestamp_utc,
            bid=10_000,
            ask=10_001,
            last=10_000.5,
            volume=1,
            source_sequence=event.source_sequence,
            symbol_context=event.symbol_context,
        )
        for event in events[40:]
    ]
    changed_engine = FeatureEngine(V1_FEATURE_SCHEMA_VERSION)
    changed = [changed_engine.update(event) for event in changed_future]
    assert snapshots[:40] == changed[:40]
