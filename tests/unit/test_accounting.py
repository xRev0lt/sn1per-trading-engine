from datetime import datetime, timedelta, timezone
from pathlib import Path

from sn1per.adapters.mt5 import Mt5Deal, Mt5Position
from sn1per.execution.accounting import LiveTradeAccounting
from sn1per.runtime import _experience_today

START = datetime(2026, 9, 3, 12, 0, tzinfo=timezone.utc)


class _Store:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def read_records(self, stream: str):
        return tuple(self.records) if stream == "executed_trades" else ()

    def record_executed_trade(self, trade) -> None:
        self.records.append(trade.to_record())


class _Adapter:
    def __init__(self, position: Mt5Position, deals: tuple[Mt5Deal, ...]) -> None:
        self.position = position
        self.deals = deals
        self.open = True

    def read_positions(self, *, symbol=None, magic=None):
        del symbol, magic
        return (self.position,) if self.open else ()

    def read_deals(self, start, end, *, symbol=None, magic=None):
        del start, end, symbol, magic
        return self.deals


def _deal(
    ticket: int,
    position_id: int,
    side: str,
    entry: str,
    price: float,
    when: datetime,
    *,
    reason: str = "OTHER",
) -> Mt5Deal:
    return Mt5Deal(
        ticket=ticket,
        order_id=ticket + 100,
        position_id=position_id,
        symbol="WINV26",
        side=side,
        entry_type=entry,
        volume=1.0,
        price=price,
        timestamp_utc=when,
        profit=0.0,
        swap=0.0,
        commission=0.0,
        fee=0.0,
        magic=91001,
        reason=reason,
    )


def _position(side: str, ticket: int, price: float) -> Mt5Position:
    return Mt5Position(
        symbol="WINV26",
        side=side,
        volume=1.0,
        price_open=price,
        stop_loss=0.0,
        take_profit=0.0,
        timestamp_utc=START,
        magic=91001,
        ticket=ticket,
    )


def test_open_position_is_not_accounted_until_authoritative_close() -> None:
    store = _Store()
    adapter = _Adapter(
        _position("LONG", 7, 100.0),
        (_deal(11, 7, "LONG", "IN", 100.0, START),),
    )
    accounting = LiveTradeAccounting(adapter, store, symbol="WINV26")

    assert accounting.reconcile(START + timedelta(seconds=1)) == ()
    assert store.records == []


def test_long_tp_close_uses_actual_exit_and_is_idempotent() -> None:
    store = _Store()
    adapter = _Adapter(
        _position("LONG", 7, 100.0),
        (
            _deal(11, 7, "LONG", "IN", 100.0, START),
            _deal(12, 7, "SHORT", "OUT", 150.0, START + timedelta(seconds=5), reason="TP"),
        ),
    )
    accounting = LiveTradeAccounting(adapter, store, symbol="WINV26")
    accounting.reconcile(START + timedelta(seconds=1))
    adapter.open = False

    closed = accounting.reconcile(START + timedelta(seconds=6))
    assert len(closed) == 1
    assert closed[0].realized_points == 50.0
    assert closed[0].outcome == "WIN"
    assert closed[0].close_reason == "TP"
    assert closed[0].closing_deal_ids == (12,)
    assert accounting.reconcile(START + timedelta(seconds=7)) == ()
    assert len(store.records) == 1

    restarted = LiveTradeAccounting(adapter, store, symbol="WINV26")
    assert restarted.reconcile(START + timedelta(seconds=8)) == ()
    assert len(store.records) == 1


def test_short_loss_and_non_barrier_close_have_correct_sign_and_reason() -> None:
    store = _Store()
    adapter = _Adapter(
        _position("SHORT", 8, 200.0),
        (
            _deal(21, 8, "SHORT", "IN", 200.0, START),
            _deal(22, 8, "LONG", "OUT", 225.0, START + timedelta(seconds=5)),
        ),
    )
    accounting = LiveTradeAccounting(adapter, store, symbol="WINV26")
    accounting.reconcile(START)
    adapter.open = False
    closed = accounting.reconcile(START + timedelta(seconds=6))

    assert closed[0].realized_points == -25.0
    assert closed[0].outcome == "LOSS"
    assert closed[0].close_reason == "OTHER"


def test_executed_metrics_ignore_counterfactual_labels() -> None:
    store = _Store()
    today = datetime.now(timezone.utc).isoformat()
    store.records.extend(
        [
            {
                "status": "ACCEPTED",
                "accepted_submission_timestamp_utc": today,
            },
        ]
    )

    class MetricsStore(_Store):
        def read_records(self, stream: str):
            if stream == "executions":
                return tuple(store.records)
            if stream == "executed_trades":
                return (
                    {
                        "closed_at": today,
                        "realized_points": -25.0,
                        "outcome": "LOSS",
                    },
                )
            if stream == "labels":
                return (
                    {
                        "origin": "REAL",
                        "timestamp_utc": today,
                        "outcome": "TP",
                    },
                )
            if stream == "opportunities":
                return ()
            return ()

    metrics = _experience_today(
        Path("unused"), stores=(MetricsStore(),)
    )
    assert metrics["entries"] == 1
    assert metrics["trades"] == 1
    assert metrics["wins"] == 0
    assert metrics["losses"] == 1
    assert metrics["points"] == -25.0
