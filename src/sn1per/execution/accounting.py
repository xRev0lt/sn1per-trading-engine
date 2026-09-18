"""Authoritative accounting for closed live MT5 positions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from ..adapters.mt5 import Mt5Adapter, Mt5Deal, Mt5Position


@dataclass(frozen=True, slots=True)
class ExecutedTrade:
    trade_id: str
    position_id: int
    symbol: str
    side: str
    quantity: float
    entry_price: float
    exit_price: float
    opened_at: str
    closed_at: str
    realized_points: float
    outcome: str
    close_reason: str
    opening_deal_id: int | None
    closing_deal_ids: tuple[int, ...]
    order_ids: tuple[int, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            "trade_id": self.trade_id,
            "position_id": self.position_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "opened_at": self.opened_at,
            "closed_at": self.closed_at,
            "realized_points": self.realized_points,
            "outcome": self.outcome,
            "close_reason": self.close_reason,
            "opening_deal_id": self.opening_deal_id,
            "closing_deal_ids": list(self.closing_deal_ids),
            "order_ids": list(self.order_ids),
        }


@dataclass(slots=True)
class _OpenTrade:
    position: Mt5Position
    opened_at: datetime


class LiveTradeAccounting:
    """Reconcile open positions to MT5 closing deals exactly once."""

    def __init__(
        self,
        adapter: Mt5Adapter,
        store: Any,
        *,
        symbol: str,
        magic: int = 91001,
        history_days: int = 7,
        record_trade: Callable[[ExecutedTrade], None] | None = None,
    ) -> None:
        self.adapter = adapter
        self.store = store
        self.record_trade = record_trade or store.record_executed_trade
        self.symbol = symbol
        self.magic = magic
        self.history_days = history_days
        self._open: dict[str, _OpenTrade] = {}
        self._closed_ids = {
            str(record.get("trade_id"))
            for record in store.read_records("executed_trades")
            if record.get("trade_id") is not None
        }

    def reconcile(
        self, now: datetime | None = None, *, positions: tuple[Mt5Position, ...] | None = None
    ) -> tuple[ExecutedTrade, ...]:
        current = (
            self.adapter.read_positions(symbol=self.symbol, magic=self.magic)
            if positions is None
            else tuple(p for p in positions if p.symbol == self.symbol)
        )
        current_ids = {self._position_key(position): position for position in current}
        for key, position in current_ids.items():
            self._open.setdefault(
                key,
                _OpenTrade(position=position, opened_at=position.timestamp_utc),
            )

        end = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)
        start = end - timedelta(days=self.history_days)
        deals = self.adapter.read_deals(start, end, symbol=self.symbol, magic=self.magic)
        by_position: dict[int, list[Mt5Deal]] = {}
        for deal in deals:
            if deal.position_id:
                by_position.setdefault(deal.position_id, []).append(deal)

        closed: list[ExecutedTrade] = []
        for position_key, tracked in tuple(self._open.items()):
            if position_key in current_ids:
                continue
            position_id = tracked.position.ticket
            closing = self._closing_deals(by_position.get(position_id, ()), tracked)
            if not closing:
                continue
            trade = self._build_trade(tracked, closing, by_position.get(position_id, ()))
            if trade.trade_id not in self._closed_ids:
                self.record_trade(trade)
                self._closed_ids.add(trade.trade_id)
                closed.append(trade)
            del self._open[position_key]

        # Recover a close that happened while the runtime was stopped.
        active_position_ids = {position.ticket for position in current if position.ticket}
        for position_id, position_deals in by_position.items():
            if position_id in active_position_ids:
                continue
            opening = next((deal for deal in position_deals if deal.entry_type == "IN"), None)
            closing = [deal for deal in position_deals if deal.entry_type in {"OUT", "OUT_BY"}]
            trade_id = f"position:{position_id}"
            if opening is None or not closing or trade_id in self._closed_ids:
                continue
            trade = self._build_from_deals(opening, closing, position_id)
            self.record_trade(trade)
            self._closed_ids.add(trade.trade_id)
            closed.append(trade)
        return tuple(closed)

    @staticmethod
    def _position_key(position: Mt5Position) -> str:
        if position.ticket:
            return f"position:{position.ticket}"
        return (
            f"position:{position.symbol}:{position.timestamp_utc.isoformat()}:{position.price_open}"
        )

    @staticmethod
    def _closing_deals(deals: tuple[Mt5Deal, ...], tracked: _OpenTrade) -> list[Mt5Deal]:
        return [
            deal
            for deal in deals
            if deal.entry_type in {"OUT", "OUT_BY"} and deal.timestamp_utc >= tracked.opened_at
        ]

    def _build_trade(
        self, tracked: _OpenTrade, closing: list[Mt5Deal], all_deals: list[Mt5Deal]
    ) -> ExecutedTrade:
        position = tracked.position
        opening = next((deal for deal in all_deals if deal.entry_type == "IN"), None)
        return self._build_from_values(
            trade_id=(
                f"position:{position.ticket}" if position.ticket else self._position_key(position)
            ),
            position_id=position.ticket,
            symbol=position.symbol,
            side=position.side,
            quantity=position.volume,
            entry_price=position.price_open,
            opened_at=position.timestamp_utc,
            opening_deal_id=opening.ticket if opening else None,
            closing=closing,
        )

    def _build_from_deals(
        self, opening: Mt5Deal, closing: list[Mt5Deal], position_id: int
    ) -> ExecutedTrade:
        return self._build_from_values(
            trade_id=f"position:{position_id}",
            position_id=position_id,
            symbol=opening.symbol,
            side=opening.side,
            quantity=opening.volume,
            entry_price=opening.price,
            opened_at=opening.timestamp_utc,
            opening_deal_id=opening.ticket,
            closing=closing,
        )

    @staticmethod
    def _build_from_values(
        *,
        trade_id: str,
        position_id: int,
        symbol: str,
        side: str,
        quantity: float,
        entry_price: float,
        opened_at: datetime,
        opening_deal_id: int | None,
        closing: list[Mt5Deal],
    ) -> ExecutedTrade:
        closed_volume = sum(deal.volume for deal in closing)
        exit_price = (
            sum(deal.price * deal.volume for deal in closing) / closed_volume
            if closed_volume
            else closing[-1].price
        )
        direction = 1.0 if side == "LONG" else -1.0
        realized = direction * (exit_price - entry_price)
        outcome = "WIN" if realized > 0 else "LOSS" if realized < 0 else "BREAKEVEN"
        reasons = {deal.reason for deal in closing}
        close_reason = (
            next(iter(reasons))
            if len(reasons) == 1 and next(iter(reasons)) in {"TP", "SL"}
            else "OTHER"
        )
        return ExecutedTrade(
            trade_id=trade_id,
            position_id=position_id,
            symbol=symbol,
            side=side,
            quantity=quantity,
            entry_price=entry_price,
            exit_price=exit_price,
            opened_at=opened_at.astimezone(timezone.utc).isoformat(),
            closed_at=(
                max(deal.timestamp_utc for deal in closing).astimezone(timezone.utc).isoformat()
            ),
            realized_points=realized,
            outcome=outcome,
            close_reason=close_reason,
            opening_deal_id=opening_deal_id,
            closing_deal_ids=tuple(deal.ticket for deal in closing),
            order_ids=tuple(deal.order_id for deal in closing),
        )
