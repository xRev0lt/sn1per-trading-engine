from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from sn1per.adapters.mt5 import (
    Mt5Adapter,
    SessionContextResolution,
    SymbolCapabilities,
    select_instrument,
)
from sn1per.cli import diagnostic_report


class FakeMt5:
    TIMEFRAME_M1 = "M1"
    POSITION_TYPE_BUY = 0
    SYMBOL_TRADE_MODE_DISABLED = 0
    DEAL_TYPE_BUY = 0
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    DEAL_ENTRY_OUT_BY = 2
    DEAL_REASON_TP = 6
    DEAL_REASON_SL = 5

    def __init__(self) -> None:
        self.requested_group = None
        self.selected_symbols: list[str] = []
        self.shutdown_called = False

    def initialize(self) -> bool:
        return True

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(trade_allowed=True, tradeapi_disabled=False, build=5000)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(trade_allowed=True, trade_expert=True)

    def symbols_get(self, *, group: str) -> list[SimpleNamespace]:
        self.requested_group = group
        return [
            SimpleNamespace(
                name="WIN-B",
                visible=True,
                trade_mode=0,
                trade_tick_size=5.0,
                digits=0,
                volume_min=1.0,
                volume_max=10.0,
                volume_step=1.0,
                filling_mode=2,
            ),
            SimpleNamespace(
                name="WIN-A",
                visible=True,
                trade_mode=1,
                trade_tick_size=5.0,
                digits=0,
                volume_min=1.0,
                volume_max=10.0,
                volume_step=1.0,
                filling_mode=2,
            ),
            SimpleNamespace(name="OTHER", visible=True, trade_mode=1),
        ]

    def symbol_info_tick(self, symbol: str) -> SimpleNamespace:
        assert symbol == "WIN-A"
        return SimpleNamespace(
            time=1767225600,
            time_msc=1767225600123,
            bid=100,
            ask=105,
            last=103,
            volume=4,
        )

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        assert enable is True
        self.selected_symbols.append(symbol)
        return True

    def copy_rates_from_pos(
        self, symbol: str, timeframe: str, start: int, count: int
    ) -> list[SimpleNamespace]:
        assert (symbol, timeframe, start, count) == ("WIN-A", "M1", 0, 2)
        return [
            SimpleNamespace(
                time=1767225540,
                open=95,
                high=105,
                low=90,
                close=100,
                tick_volume=12,
                real_volume=0,
                spread=5,
            ),
            SimpleNamespace(
                time=1767225600,
                open=100,
                high=110,
                low=98,
                close=108,
                tick_volume=15,
                real_volume=0,
                spread=5,
            ),
        ]

    def positions_get(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                symbol="WIN-A",
                type=0,
                volume=1,
                price_open=100,
                sl=75,
                tp=150,
                time=1767225600,
            )
        ]

    def history_deals_get(self, start, end) -> list[SimpleNamespace]:
        assert start < end
        return [
            SimpleNamespace(
                ticket=11,
                order=21,
                position_id=31,
                symbol="WIN-A",
                type=0,
                entry=0,
                volume=1,
                price=100,
                time=1767225600,
                profit=0,
                swap=0,
                commission=0,
                fee=0,
                magic=91001,
                reason=0,
            ),
            SimpleNamespace(
                ticket=12,
                order=22,
                position_id=31,
                symbol="WIN-A",
                type=1,
                entry=1,
                volume=1,
                price=150,
                time=1767225660,
                profit=50,
                swap=0,
                commission=0,
                fee=0,
                magic=91001,
                reason=6,
                comment="tp",
            ),
        ]

    def shutdown(self) -> None:
        self.shutdown_called = True

    def last_error(self) -> tuple[int, str]:
        return (0, "ok")


def test_adapter_discovers_and_normalizes_read_only_market_data() -> None:
    fake = FakeMt5()
    adapter = Mt5Adapter(fake)

    capabilities = adapter.connect()
    symbols = adapter.discover_instruments("win")
    tick = adapter.read_tick("WIN-A")
    bars = adapter.read_m1_bars("WIN-A", 2)
    positions = adapter.read_positions()
    adapter.close()

    assert capabilities.connected is True
    assert fake.requested_group == "*WIN*"
    assert [symbol.name for symbol in symbols] == ["WIN-A", "WIN-B"]
    assert fake.selected_symbols == ["WIN-A", "WIN-A"]
    assert symbols[0].trade_allowed is True
    assert symbols[1].trade_allowed is False
    assert tick.timestamp_utc == datetime(2026, 1, 1, 0, 0, 0, 123000, tzinfo=timezone.utc)
    assert len(bars) == 2
    assert positions[0].side == "LONG"
    assert fake.shutdown_called is True


def test_adapter_carries_injected_authoritative_session_bounds() -> None:
    opened = datetime(2026, 1, 1, tzinfo=timezone.utc)
    closed = opened + timedelta(hours=8)
    adapter = Mt5Adapter(
        FakeMt5(),
        session_context_provider=lambda symbol, timestamp: (opened, closed),
    )
    adapter.connect()

    tick = adapter.read_tick("WIN-A")

    assert tick.session_open_utc == opened
    assert tick.session_close_utc == closed


def test_adapter_carries_session_identity_provenance_and_fail_soft_quality() -> None:
    opened = datetime(2026, 1, 1, tzinfo=timezone.utc)
    closed = opened + timedelta(hours=8)
    adapter = Mt5Adapter(
        FakeMt5(),
        session_context_provider=lambda symbol, timestamp: SessionContextResolution(
            "b3-20260101-WIN-A",
            opened,
            closed,
            "b3-session-feed",
            "official-export:2026-01-01",
        ),
    )
    adapter.connect()
    tick = adapter.read_tick("WIN-A")
    assert tick.session_id == "b3-20260101-WIN-A"
    assert tick.session_source == "b3-session-feed"
    assert tick.session_provenance == "official-export:2026-01-01"
    assert tick.session_quality_flags == frozenset()

    unavailable = Mt5Adapter(FakeMt5())
    unavailable.connect()
    tick = unavailable.read_tick("WIN-A")
    assert tick.session_open_utc is None
    assert "missing:session_context_source" in tick.session_quality_flags

    invalid = Mt5Adapter(
        FakeMt5(),
        session_context_provider=lambda symbol, timestamp: (_ for _ in ()).throw(
            RuntimeError("source unavailable")
        ),
    )
    invalid.connect()
    assert "invalid:session_context_source" in invalid.read_tick("WIN-A").session_quality_flags


def test_adapter_normalizes_authoritative_deal_history() -> None:
    fake = FakeMt5()
    adapter = Mt5Adapter(fake)
    adapter.connect()

    deals = adapter.read_deals(
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 2, tzinfo=timezone.utc),
        symbol="WIN-A",
        magic=91001,
    )

    assert [(deal.entry_type, deal.side) for deal in deals] == [("IN", "LONG"), ("OUT", "SHORT")]
    assert deals[1].position_id == 31
    assert deals[1].reason == "TP"


def test_diagnostic_report_is_redacted_and_read_only() -> None:
    report = diagnostic_report(Mt5Adapter(FakeMt5()), "WIN", 2)

    assert report["selected_symbol"]["name"] == "WIN-A"
    assert report["m1_bars"] == {"requested": 2, "returned": 2}
    assert report["open_positions"] == 1
    assert "login" not in str(report).lower()
    assert "account" not in str(report).lower()


def test_selection_prefers_nearest_non_expired_dated_contract() -> None:
    fake = FakeMt5()
    adapter = Mt5Adapter(fake)
    adapter.connect()
    symbols = tuple(
        SymbolCapabilities(
            name=name,
            visible=True,
            trade_allowed=True,
            tick_size=5.0,
            digits=0,
            volume_min=1.0,
            volume_max=10.0,
            volume_step=1.0,
            filling_mode=2,
            expiration_time_utc=expiry,
        )
        for name, expiry in (
            ("WINZ26", datetime(2026, 12, 31, tzinfo=timezone.utc)),
            ("WINV26", datetime(2026, 11, 30, tzinfo=timezone.utc)),
            ("WING27", datetime(2027, 2, 28, tzinfo=timezone.utc)),
        )
    )

    fake.symbol_info_tick = lambda symbol: SimpleNamespace(
        time=1767225600, time_msc=1767225600123, bid=100, ask=105, last=103, volume=4
    )
    selection = select_instrument(
        adapter,
        "WIN",
        symbols,
        now_utc=datetime(2026, 9, 1, tzinfo=timezone.utc),
    )

    assert selection.symbol.name == "WINV26"
    assert "expiration metadata" in selection.rationale


def test_selection_ignores_expired_dated_contract_and_uses_alias_fallback() -> None:
    fake = FakeMt5()
    adapter = Mt5Adapter(fake)
    adapter.connect()
    symbols = (
        SymbolCapabilities(
            name="WINV25", visible=True, trade_allowed=True, tick_size=5, digits=0,
            volume_min=1, volume_max=10, volume_step=1, filling_mode=2,
            expiration_time_utc=datetime(2025, 11, 30, tzinfo=timezone.utc),
        ),
        SymbolCapabilities(
            name="WIN", visible=True, trade_allowed=True, tick_size=5, digits=0,
            volume_min=1, volume_max=10, volume_step=1, filling_mode=2,
        ),
    )
    fake.symbol_info_tick = lambda symbol: SimpleNamespace(
        time=1767225600, time_msc=1767225600123, bid=100, ask=105, last=103, volume=4
    )

    selection = select_instrument(
        adapter, "WIN", symbols, now_utc=datetime(2026, 9, 1, tzinfo=timezone.utc)
    )

    assert selection.symbol.name == "WIN"
    assert "fallback" in selection.rationale
