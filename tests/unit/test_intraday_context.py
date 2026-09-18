from datetime import datetime, timedelta, timezone

import pytest

from sn1per.adapters.mt5 import Mt5Tick
from sn1per.domain import MarketEvent
from sn1per.features import FeatureEngine, SessionContext, TimeBaseline
from sn1per.features.schema import V1_FEATURE_SCHEMA_VERSION
from sn1per.market.recorder import TickRecorder, tick_to_market_event
from sn1per.market.source import recorded_events

UTC = timezone.utc
START = datetime(2026, 1, 2, 9, tzinfo=UTC)


def _event(at: datetime, price: float = 100.0, sequence: int = 0) -> MarketEvent:
    return MarketEvent(
        timestamp_utc=at,
        bid=price - 1,
        ask=price + 1,
        last=price,
        volume=10,
        source_sequence=sequence,
        symbol_context="WING27",
    )


def test_session_context_uses_utc_and_offset_aware_timestamps() -> None:
    context = SessionContext(START, START + timedelta(hours=8))
    offset_timestamp = datetime(
        2026, 1, 2, 8, 30, tzinfo=timezone(timedelta(hours=-3))
    )

    since_open, to_close, progress = context.progress(offset_timestamp)

    assert since_open == pytest.approx(150)
    assert to_close == pytest.approx(330)
    assert progress == pytest.approx(150 / 480)


def test_timestamp_remains_utc_through_event_and_parquet_context(tmp_path) -> None:
    offset = timezone(timedelta(hours=-3))
    tick = Mt5Tick(
        "WING27",
        datetime(2026, 1, 2, 8, tzinfo=offset),
        99,
        101,
        100,
        10,
        session_open_utc=START,
        session_close_utc=START + timedelta(hours=8),
    )
    event = tick_to_market_event(tick, 0)
    metadata = TickRecorder(tmp_path).record([event], symbol="WING27", session_id="utc")
    restored = next(recorded_events(metadata.path))

    assert event.timestamp_utc == datetime(2026, 1, 2, 11, tzinfo=UTC)
    assert restored.timestamp_utc == event.timestamp_utc
    assert restored.session_open_utc == START
    assert restored.session_close_utc == START + timedelta(hours=8)


def test_baseline_does_not_use_current_session_before_finish() -> None:
    baseline = TimeBaseline(bucket_minutes=15)
    context = SessionContext(START, START + timedelta(hours=8))
    baseline.seed([(START, {"tick_rate": 10.0})], session_context=context)
    baseline.begin_session("current")

    assert baseline.ratio(START, "tick_rate", 10.0, session_context=context) == pytest.approx(1.0)
    baseline.observe(START, {"tick_rate": 100.0}, session_context=context)
    assert baseline.ratio(START, "tick_rate", 10.0, session_context=context) == pytest.approx(1.0)

    baseline.finish_session()
    baseline.begin_session("next")
    assert baseline.ratio(START, "tick_rate", 100.0, session_context=context) == pytest.approx(
        100 / 55
    )


def test_v1_time_features_are_causal_and_regime_is_contextual() -> None:
    context = SessionContext(START, START + timedelta(hours=1))
    baseline = TimeBaseline()
    baseline.seed(
        [
            (
                START,
                {
                    "tick_rate": 1.0,
                    "volume": 10.0,
                    "volatility": 1.0,
                    "range": 1.0,
                    "spread": 2.0,
                },
            )
        ],
        session_context=context,
    )
    engine = FeatureEngine(
        V1_FEATURE_SCHEMA_VERSION,
        session_context=context,
        time_baseline=baseline,
        session_id="current",
    )
    snapshots = [
        engine.update(_event(START + timedelta(seconds=index), 100 + index, index))
        for index in range(60)
    ]

    mature = snapshots[-1]
    assert mature.numeric_features["minutes_since_session_open"] == pytest.approx(59 / 60)
    assert mature.numeric_features["minutes_to_session_close"] == pytest.approx(59 + 1 / 60)
    assert mature.numeric_features["normalized_session_progress"] == pytest.approx(59 / 3600)
    assert "liquidity_activity_regime" in mature.context_features
    assert mature.numeric_features["liquidity_activity_regime"] in {0.0, 1.0, 2.0, 3.0}

    assert snapshots[0].numeric_features["minutes_since_session_open"] == pytest.approx(0)
    assert snapshots[0].numeric_features["relative_tick_rate_by_time"] == pytest.approx(1)
    engine.finish_session()
