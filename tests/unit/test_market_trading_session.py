from datetime import date, datetime, time, timezone

from sn1per.domain import MarketEvent
from sn1per.market.calendar import (
    B3WinTradingCalendar,
    WinCalendarRule,
    apply_market_session,
)
from sn1per.market.recorder import TickRecorder
from sn1per.replay.runner import replay_session


def utc(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 9, 3, hour, minute, tzinfo=timezone.utc)


def test_win_regular_session_uses_official_b3_window_and_timezone() -> None:
    result = B3WinTradingCalendar().resolve("WINV26", utc(15))

    assert result is not None
    assert result.session_open_utc == utc(12)
    assert result.session_close_utc == utc(21, 25)
    assert result.timezone == "America/Sao_Paulo"
    assert result.exception is None
    assert "B3-WIN-2026" in result.provenance


def test_market_context_replaces_canonical_context_but_preserves_broker_context() -> None:
    event = MarketEvent(
        timestamp_utc=utc(22),
        bid=1,
        ask=2,
        last=1.5,
        session_open_utc=utc(3),
        session_close_utc=datetime(2026, 9, 4, 3, tzinfo=timezone.utc),
        session_id="MT5:WINV26:2026-09-03:0",
        session_source="MT5_MQL5_SYMBOL_INFO_SESSION_TRADE",
        session_provenance="server=Rico-DEMO;session_count=1",
    )
    derived = apply_market_session(event, B3WinTradingCalendar().resolve("WINV26", utc(22)))

    assert derived.session_open_utc == utc(12)
    assert derived.session_close_utc == utc(21, 25)
    assert derived.market_session_id == derived.session_id
    assert derived.broker_session_open_utc == utc(3)
    assert derived.broker_session_close_utc == datetime(2026, 9, 4, 3, tzinfo=timezone.utc)
    assert "session_semantics:broker_market_divergence" in derived.flags


def test_replay_derives_market_context_and_post_close_progress_does_not_extend_session(
    tmp_path,
) -> None:
    events = [
        MarketEvent(
            utc(12),
            1,
            2,
            1.5,
            source_sequence=0,
            symbol_context="WINV26",
            session_open_utc=utc(3),
            session_close_utc=datetime(2026, 9, 4, 3, tzinfo=timezone.utc),
            session_id="MT5:WINV26:2026-09-03:0",
            session_source="MT5",
            session_provenance="native",
        ),
        MarketEvent(
            utc(22),
            1,
            2,
            1.5,
            source_sequence=1,
            symbol_context="WINV26",
            session_open_utc=utc(3),
            session_close_utc=datetime(2026, 9, 4, 3, tzinfo=timezone.utc),
            session_id="MT5:WINV26:2026-09-03:0",
            session_source="MT5",
            session_provenance="native",
        ),
    ]
    recorded = TickRecorder(tmp_path).record(events, symbol="WINV26", session_id="raw-session")

    result = replay_session(
        recorded.path, schema_version="features-v1", market_calendar=B3WinTradingCalendar()
    )

    assert result.events[-1].session_close_utc == utc(21, 25)
    assert result.snapshots[-1].numeric_features["normalized_session_progress"] == 1.0
    assert result.events[-1].broker_session_close_utc == datetime(
        2026, 9, 4, 3, tzinfo=timezone.utc
    )


def test_expiry_and_unsupported_future_schedule_are_explicit() -> None:
    expiry = B3WinTradingCalendar().resolve(
        "WINV26", datetime(2026, 10, 14, 15, tzinfo=timezone.utc)
    )
    assert expiry is not None
    assert expiry.session_close_utc == datetime(2026, 10, 14, 20, tzinfo=timezone.utc)
    assert expiry.exception == "EXPIRY"

    assert (
        B3WinTradingCalendar().resolve("WINV26", datetime(2027, 1, 4, 14, tzinfo=timezone.utc))
        is None
    )

    custom = WinCalendarRule(
        year=2027,
        rule_version="B3-WIN-2027-OFFICIAL-CHANGE",
        regular_open=time(10),
        regular_close=time(18),
        holidays=frozenset({date(2027, 1, 4)}),
    )
    calendar = B3WinTradingCalendar({2027: custom})
    assert calendar.resolve(
        "WING27", datetime(2027, 1, 5, 14, tzinfo=timezone.utc)
    ).session_open_utc == datetime(2027, 1, 5, 13, tzinfo=timezone.utc)
