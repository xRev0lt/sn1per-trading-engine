"""Deterministic, quote-aware simulated execution for replay only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from ..domain import DecisionSide, MarketEvent


class TradeOutcome(StrEnum):
    TP = "TP"
    SL = "SL"
    UNRESOLVED = "UNRESOLVED"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True, slots=True)
class SimulatedTrade:
    trade_id: int
    side: DecisionSide
    quantity: float
    opened_timestamp_utc: datetime
    entry_price: float
    target_price: float
    stop_price: float
    closed_timestamp_utc: datetime | None
    exit_price: float | None
    outcome: TradeOutcome
    gross_points: float


@dataclass(slots=True)
class SimulatedExecution:
    """Maintain at most one position and resolve it only on later events."""

    quantity: float = 1.0
    target_points: float = 50.0
    stop_points: float = 25.0
    _open: SimulatedTrade | None = None
    _trades: list[SimulatedTrade] | None = None
    _next_trade_id: int = 1

    def __post_init__(self) -> None:
        if self.quantity <= 0 or self.target_points <= 0 or self.stop_points <= 0:
            raise ValueError("execution quantity and barriers must be positive")
        self._trades = []

    @property
    def open_trade(self) -> SimulatedTrade | None:
        return self._open

    @property
    def trades(self) -> tuple[SimulatedTrade, ...]:
        return tuple(self._trades or ())

    def process_event(self, event: MarketEvent) -> None:
        """Resolve an existing trade using this event's executable exit quotes."""
        if self._open is None:
            return
        trade = self._open
        if trade.side is DecisionSide.LONG:
            target_hit = event.bid >= trade.target_price
            stop_hit = event.bid <= trade.stop_price
            exit_price = event.bid
        else:
            target_hit = event.ask <= trade.target_price
            stop_hit = event.ask >= trade.stop_price
            exit_price = event.ask
        if target_hit and stop_hit:
            self._close(event, TradeOutcome.AMBIGUOUS, exit_price, 0.0)
        elif target_hit:
            self._close(event, TradeOutcome.TP, exit_price, self.target_points)
        elif stop_hit:
            self._close(event, TradeOutcome.SL, exit_price, -self.stop_points)

    def enter(self, event: MarketEvent, side: DecisionSide) -> SimulatedTrade | None:
        """Open at ask for LONG or bid for SHORT; never replaces an open trade."""
        if self._open is not None or side is DecisionSide.NONE:
            return None
        if side is DecisionSide.LONG:
            entry = event.ask
            target = entry + self.target_points
            stop = entry - self.stop_points
        elif side is DecisionSide.SHORT:
            entry = event.bid
            target = entry - self.target_points
            stop = entry + self.stop_points
        else:
            return None
        trade = SimulatedTrade(
            trade_id=self._next_trade_id,
            side=side,
            quantity=self.quantity,
            opened_timestamp_utc=event.timestamp_utc,
            entry_price=entry,
            target_price=target,
            stop_price=stop,
            closed_timestamp_utc=None,
            exit_price=None,
            outcome=TradeOutcome.UNRESOLVED,
            gross_points=0.0,
        )
        self._next_trade_id += 1
        self._open = trade
        self._trades.append(trade)
        return trade

    def finalize(self) -> None:
        """Keep an end-of-session position as UNRESOLVED without inventing an exit."""

    def _close(
        self, event: MarketEvent, outcome: TradeOutcome, exit_price: float, points: float
    ) -> None:
        if self._open is None:
            return
        trade = self._open
        closed = SimulatedTrade(
            trade_id=trade.trade_id,
            side=trade.side,
            quantity=trade.quantity,
            opened_timestamp_utc=trade.opened_timestamp_utc,
            entry_price=trade.entry_price,
            target_price=trade.target_price,
            stop_price=trade.stop_price,
            closed_timestamp_utc=event.timestamp_utc,
            exit_price=exit_price,
            outcome=outcome,
            gross_points=points,
        )
        self._trades[-1] = closed
        self._open = None
