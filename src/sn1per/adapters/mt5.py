"""MetaTrader 5 market-data and execution adapter.

The MetaTrader5 package is intentionally imported lazily here. Domain contracts
remain dependency-free and the adapter can be tested with a small fake API.
"""

from __future__ import annotations

import importlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from types import ModuleType
from typing import Any, Callable


class Mt5Error(RuntimeError):
    """Base error for MT5 integration failures."""


class Mt5UnavailableError(Mt5Error):
    """Raised when the MT5 Python integration is not installed."""


class Mt5ConnectionError(Mt5Error):
    """Raised when the local terminal cannot be initialized or queried."""


class Mt5ReadError(Mt5Error):
    """Raised when a read-only MT5 query fails."""


class Mt5ExecutionError(Mt5Error):
    """Raised when an order cannot be safely constructed or submitted."""


@dataclass(frozen=True, slots=True)
class EnvironmentCapabilities:
    connected: bool
    trade_allowed: bool
    expert_advisors_allowed: bool
    terminal_build: int | None
    demo_account: bool | None = None


@dataclass(frozen=True, slots=True)
class SymbolCapabilities:
    name: str
    visible: bool
    trade_allowed: bool
    tick_size: float
    digits: int
    volume_min: float
    volume_max: float
    volume_step: float
    filling_mode: int
    expiration_time_utc: datetime | None = None
    start_time_utc: datetime | None = None
    trade_stops_level: int = 0
    trade_freeze_level: int = 0
    point_size: float = 0.0


@dataclass(frozen=True, slots=True)
class SymbolSelection:
    """The single production symbol choice and the evidence for that choice."""

    symbol: SymbolCapabilities
    tick: "Mt5Tick"
    rationale: str


@dataclass(frozen=True, slots=True)
class SessionContextResolution:
    """Authoritative session identity and bounds returned by the runtime boundary."""

    session_id: str | None
    session_open_utc: datetime | None
    session_close_utc: datetime | None
    source: str
    provenance: str
    quality_flags: frozenset[str] = frozenset()

    @property
    def valid(self) -> bool:
        return (
            self.session_id is not None
            and self.session_open_utc is not None
            and self.session_close_utc is not None
            and bool(self.source.strip())
            and bool(self.provenance.strip())
            and self.session_open_utc <= self.session_close_utc
            and not self.quality_flags
        )


@dataclass(frozen=True, slots=True)
class Mt5Tick:
    symbol: str
    timestamp_utc: datetime
    bid: float
    ask: float
    last: float
    volume: float
    flags: int = 0
    session_open_utc: datetime | None = None
    session_close_utc: datetime | None = None
    session_id: str | None = None
    session_source: str | None = None
    session_provenance: str | None = None
    session_quality_flags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Mt5M1Bar:
    symbol: str
    timestamp_utc: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: int
    real_volume: int
    spread: int


@dataclass(frozen=True, slots=True)
class Mt5Position:
    symbol: str
    side: str
    volume: float
    price_open: float
    stop_loss: float
    take_profit: float
    timestamp_utc: datetime
    magic: int = 0
    comment: str = ""
    ticket: int = 0


@dataclass(frozen=True, slots=True)
class Mt5Deal:
    ticket: int
    order_id: int
    position_id: int
    symbol: str
    side: str
    entry_type: str
    volume: float
    price: float
    timestamp_utc: datetime
    profit: float
    swap: float
    commission: float
    fee: float
    magic: int
    reason: str
    comment: str = ""


@dataclass(frozen=True, slots=True)
class Mt5ExecutionResult:
    status: str
    symbol: str
    side: str
    reason: str
    quantity: float = 0.0
    entry_price: float | None = None
    target_price: float | None = None
    stop_price: float | None = None
    retcode: int | None = None
    order_id: int | None = None
    deal_id: int | None = None
    filling_mode: int | None = None
    order_check_attempted: bool = False
    order_check_retcode: int | None = None
    order_check_comment: str | None = None
    order_check_result: str | None = None
    submission_retcode: int | None = None
    submission_comment: str | None = None
    submission_result: str | None = None
    submission_attempted: bool = False
    diagnostic_code: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def rejected(
        cls,
        *,
        symbol: str,
        side: str,
        reason: str,
        quantity: float = 0.0,
        entry: float | None = None,
        target: float | None = None,
        stop: float | None = None,
        filling_mode: int | None = None,
        order_check_attempted: bool = False,
        order_check_retcode: int | None = None,
        order_check_comment: str | None = None,
        order_check_result: str | None = None,
        submission_retcode: int | None = None,
        submission_comment: str | None = None,
        submission_result: str | None = None,
        submission_attempted: bool = False,
        diagnostic_code: str | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> "Mt5ExecutionResult":
        return cls(
            status="REJECTED",
            symbol=symbol,
            side=side,
            reason=reason,
            quantity=quantity,
            entry_price=entry,
            target_price=target,
            stop_price=stop,
            filling_mode=filling_mode,
            order_check_attempted=order_check_attempted,
            order_check_retcode=order_check_retcode,
            order_check_comment=order_check_comment,
            order_check_result=order_check_result,
            submission_retcode=submission_retcode,
            submission_comment=submission_comment,
            submission_result=submission_result,
            submission_attempted=submission_attempted,
            diagnostic_code=diagnostic_code,
            diagnostics=dict(diagnostics or {}),
        )


def is_order_check_success(result: Any, api: Any | None = None) -> bool:
    """Interpret an MT5 MqlTradeCheckResult, whose successful retcode is 0."""
    retcode = int(_value(result, "retcode", -1))
    check_code = int(getattr(api, "TRADE_RETCODE_CHECK", 0)) if api is not None else 0
    return retcode in {0, check_code}


def is_order_send_success(result: Any, api: Any | None = None) -> bool:
    """Interpret an MT5 MqlTradeResult using order-send success retcodes only."""
    retcode = int(_value(result, "retcode", -1))
    done = int(getattr(api, "TRADE_RETCODE_DONE", 10009)) if api is not None else 10009
    partial = int(
        getattr(api, "TRADE_RETCODE_DONE_PARTIAL", 10010)
        if api is not None
        else 10010
    )
    return retcode in {done, partial}


def _value(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    try:
        return item[name]
    except (IndexError, KeyError, TypeError):
        pass
    return getattr(item, name, default)


def _utc_from_seconds(value: Any) -> datetime:
    return datetime.fromtimestamp(float(value or 0), tz=timezone.utc)


def _optional_utc(value: Any) -> datetime | None:
    if value in (None, "", 0, 0.0):
        return None
    try:
        return _utc_from_seconds(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _utc_from_tick(item: Any) -> datetime:
    milliseconds = _value(item, "time_msc")
    if milliseconds:
        return datetime.fromtimestamp(float(milliseconds) / 1000, tz=timezone.utc)
    return _utc_from_seconds(_value(item, "time"))


def _last_error(api: Any) -> str:
    error = getattr(api, "last_error", None)
    if callable(error):
        value = error()
        if isinstance(value, tuple) and len(value) >= 2:
            return f"{value[0]}: {value[1]}"
        return str(value)
    return "unknown MT5 error"


class Mt5Adapter:
    """Narrow gateway to the currently connected MT5 terminal."""

    def __init__(
        self,
        api: ModuleType | Any | None = None,
        *,
        session_context_provider: Callable[
            [str, datetime],
            SessionContextResolution | tuple[datetime, datetime] | None,
        ]
        | None = None,
    ) -> None:
        self._api = api
        self._session_context_provider = session_context_provider
        self._connected = False
        self._capabilities: EnvironmentCapabilities | None = None

    @property
    def is_demo_account(self) -> bool | None:
        return self._capabilities.demo_account if self._capabilities else None

    @property
    def api(self) -> Any:
        if self._api is None:
            try:
                self._api = importlib.import_module("MetaTrader5")
            except ImportError as exc:
                raise Mt5UnavailableError(
                    "MetaTrader5 is not installed; install the optional 'mt5' extra"
                ) from exc
        return self._api

    def connect(self) -> EnvironmentCapabilities:
        try:
            initialized = self.api.initialize()
        except (OSError, RuntimeError) as exc:
            raise Mt5ConnectionError(f"MT5 initialization failed: {exc}") from exc
        if not initialized:
            raise Mt5ConnectionError(f"MT5 initialization failed: {_last_error(self.api)}")

        terminal = self.api.terminal_info()
        if terminal is None:
            error = _last_error(self.api)
            raise Mt5ConnectionError(f"MT5 terminal information unavailable: {error}")
        if not bool(_value(terminal, "connected", True)):
            raise Mt5ConnectionError("MT5 terminal is not connected")
        account = self.api.account_info()
        self._connected = True
        self._capabilities = EnvironmentCapabilities(
            connected=True,
            trade_allowed=bool(_value(terminal, "trade_allowed", False))
            and bool(_value(account, "trade_allowed", True)),
            expert_advisors_allowed=not bool(_value(terminal, "tradeapi_disabled", False))
            and bool(_value(account, "trade_expert", True)),
            terminal_build=_value(terminal, "build"),
            demo_account=(
                bool(
                    _value(account, "trade_mode")
                    == getattr(self.api, "ACCOUNT_TRADE_MODE_DEMO", 0)
                )
                if _value(account, "trade_mode") is not None
                else None
            ),
        )
        return self._capabilities

    def close(self) -> None:
        if self._api is not None and self._connected:
            self._api.shutdown()
        self._connected = False
        self._capabilities = None

    def __enter__(self) -> "Mt5Adapter":
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _require_connection(self) -> Any:
        if not self._connected:
            raise Mt5ConnectionError("MT5 adapter is not connected")
        return self.api

    def discover_instruments(self, root: str) -> tuple[SymbolCapabilities, ...]:
        """Discover symbols containing the configured logical instrument root."""
        api = self._require_connection()
        requested_root = root.strip().upper()
        if not requested_root:
            raise ValueError("instrument root must not be empty")
        symbols = api.symbols_get(group=f"*{requested_root}*")
        if symbols is None:
            raise Mt5ReadError(f"symbol discovery failed: {_last_error(api)}")
        normalized = [
            self._normalize_symbol(symbol)
            for symbol in symbols
            if requested_root in str(_value(symbol, "name", "")).upper()
        ]
        return tuple(sorted(normalized, key=lambda symbol: symbol.name))

    def select_instrument(self, root: str) -> SymbolSelection:
        return select_instrument(self, root)

    def read_tick(self, symbol: str) -> Mt5Tick:
        api = self._require_connection()
        self._select_symbol(symbol)
        tick = api.symbol_info_tick(symbol)
        if tick is None:
            raise Mt5ReadError(f"tick query failed for {symbol}: {_last_error(api)}")
        timestamp_utc = _utc_from_tick(tick)
        if timestamp_utc == datetime.fromtimestamp(0, tz=timezone.utc):
            raise Mt5ReadError(f"no current tick available for {symbol}")
        session = self._session_context(symbol, timestamp_utc)
        return Mt5Tick(
            symbol=symbol,
            timestamp_utc=timestamp_utc,
            bid=float(_value(tick, "bid", 0)),
            ask=float(_value(tick, "ask", 0)),
            last=float(_value(tick, "last", 0)),
            volume=float(_value(tick, "volume", 0)),
            flags=int(_value(tick, "flags", 0)),
            session_open_utc=session.session_open_utc,
            session_close_utc=session.session_close_utc,
            session_id=session.session_id,
            session_source=session.source,
            session_provenance=session.provenance,
            session_quality_flags=session.quality_flags,
        )

    def stream_ticks(
        self,
        symbol: str,
        *,
        stop_event: Any,
        poll_interval: float = 0.1,
        max_ticks: int | None = None,
        duration_seconds: float | None = None,
    ) -> Any:
        """Poll distinct current ticks until stopped, bounded, or timed out."""
        if poll_interval < 0:
            raise ValueError("poll interval must not be negative")
        if max_ticks is not None and max_ticks <= 0:
            raise ValueError("max ticks must be positive")
        if duration_seconds is not None and duration_seconds <= 0:
            raise ValueError("duration must be positive")

        import time

        started = time.monotonic()
        last_key: tuple[Any, ...] | None = None
        yielded = 0
        while not stop_event.is_set():
            if duration_seconds is not None and time.monotonic() - started >= duration_seconds:
                return
            poll_started = time.monotonic()
            tick = self.read_tick(symbol)
            key = (tick.timestamp_utc, tick.bid, tick.ask, tick.last, tick.volume, tick.flags)
            if key != last_key:
                yield tick
                last_key = key
                yielded += 1
                if max_ticks is not None and yielded >= max_ticks:
                    return
            # Account for downstream processing instead of adding it to every poll.
            # On overrun skip the missed slot and wait normally; never catch up in a spin.
            remaining = poll_interval - (time.monotonic() - poll_started)
            delay = remaining if remaining > 0 else poll_interval
            if stop_event.wait(delay):
                return

    def read_historical_ticks(
        self, symbol: str, start_utc: datetime, end_utc: datetime
    ) -> tuple[Mt5Tick, ...]:
        """Read one half-open UTC historical interval through the MT5 boundary."""
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("historical interval timestamps must be timezone-aware")
        start = start_utc.astimezone(timezone.utc)
        end = end_utc.astimezone(timezone.utc)
        if end <= start:
            raise ValueError("historical interval must have a positive duration")
        api = self._require_connection()
        self._select_symbol(symbol)
        flags = getattr(api, "COPY_TICKS_ALL", 0)
        ticks = api.copy_ticks_range(symbol, start, end, flags)
        if ticks is None:
            raise Mt5ReadError(f"historical tick query failed for {symbol}: {_last_error(api)}")
        normalized = []
        for item in ticks:
            timestamp_utc = _utc_from_tick(item)
            session = self._session_context(symbol, timestamp_utc)
            normalized.append(
                Mt5Tick(
                    symbol=symbol,
                    timestamp_utc=timestamp_utc,
                    bid=float(_value(item, "bid", 0)),
                    ask=float(_value(item, "ask", 0)),
                    last=float(_value(item, "last", 0)),
                    volume=float(_value(item, "volume", 0)),
                    flags=int(_value(item, "flags", 0)),
                    session_open_utc=session.session_open_utc,
                    session_close_utc=session.session_close_utc,
                    session_id=session.session_id,
                    session_source=session.source,
                    session_provenance=session.provenance,
                    session_quality_flags=session.quality_flags,
                )
            )
        return tuple(sorted(normalized, key=lambda tick: tick.timestamp_utc))

    def _session_context(
        self, symbol: str, timestamp_utc: datetime
    ) -> SessionContextResolution:
        """Ask the injected exchange/runtime boundary for authoritative UTC context."""
        if self._session_context_provider is None:
            return SessionContextResolution(
                None,
                None,
                None,
                "unavailable",
                "no_provider",
                frozenset({"missing:session_context_source"}),
            )
        try:
            result = self._session_context_provider(
                symbol, timestamp_utc.astimezone(timezone.utc)
            )
        except (OSError, RuntimeError, ValueError):
            return SessionContextResolution(
                None,
                None,
                None,
                "unavailable",
                "provider_error",
                frozenset({"invalid:session_context_source"}),
            )
        if result is None:
            return SessionContextResolution(
                None,
                None,
                None,
                "unavailable",
                "provider_no_session",
                frozenset({"missing:session_context"}),
            )
        if isinstance(result, SessionContextResolution):
            if not result.valid:
                return SessionContextResolution(
                    result.session_id,
                    None,
                    None,
                    result.source,
                    result.provenance,
                    result.quality_flags or frozenset({"invalid:session_context"}),
                )
            session_id = result.session_id
            opened, closed = result.session_open_utc, result.session_close_utc
            source, provenance = result.source, result.provenance
        else:
            try:
                opened, closed = result
            except (TypeError, ValueError):
                return SessionContextResolution(
                    None,
                    None,
                    None,
                    "unavailable",
                    "provider_invalid_result",
                    frozenset({"invalid:session_context_source"}),
                )
            session_id = None
            source, provenance = "injected_provider", "provider_tuple"
        if (
            opened is None
            or closed is None
            or opened.tzinfo is None
            or closed.tzinfo is None
        ):
            return SessionContextResolution(
                session_id,
                None,
                None,
                source,
                provenance,
                frozenset({"invalid:session_context_bounds"}),
            )
        opened = opened.astimezone(timezone.utc)
        closed = closed.astimezone(timezone.utc)
        if closed <= opened or not opened <= timestamp_utc.astimezone(timezone.utc) <= closed:
            return SessionContextResolution(
                session_id,
                opened,
                closed,
                source,
                provenance,
                frozenset({"invalid:session_context_bounds"}),
            )
        return SessionContextResolution(
            session_id,
            opened,
            closed,
            source,
            provenance,
        )

    def read_m1_bars(self, symbol: str, count: int = 100) -> tuple[Mt5M1Bar, ...]:
        if count <= 0:
            raise ValueError("bar count must be positive")
        api = self._require_connection()
        self._select_symbol(symbol)
        rates = api.copy_rates_from_pos(symbol, api.TIMEFRAME_M1, 0, count)
        if rates is None:
            raise Mt5ReadError(f"M1 bar query failed for {symbol}: {_last_error(api)}")
        return tuple(
            Mt5M1Bar(
                symbol=symbol,
                timestamp_utc=_utc_from_seconds(_value(rate, "time")),
                open=float(_value(rate, "open", 0)),
                high=float(_value(rate, "high", 0)),
                low=float(_value(rate, "low", 0)),
                close=float(_value(rate, "close", 0)),
                tick_volume=int(_value(rate, "tick_volume", 0)),
                real_volume=int(_value(rate, "real_volume", 0)),
                spread=int(_value(rate, "spread", 0)),
            )
            for rate in rates
        )

    def read_positions(
        self, *, symbol: str | None = None, magic: int | None = None
    ) -> tuple[Mt5Position, ...]:
        api = self._require_connection()
        positions = api.positions_get()
        if positions is None:
            raise Mt5ReadError(f"position query failed: {_last_error(api)}")
        buy_type = getattr(api, "POSITION_TYPE_BUY", 0)
        normalized = tuple(
            Mt5Position(
                symbol=str(_value(position, "symbol", "")),
                side="LONG" if _value(position, "type") == buy_type else "SHORT",
                volume=float(_value(position, "volume", 0)),
                price_open=float(_value(position, "price_open", 0)),
                stop_loss=float(_value(position, "sl", 0)),
                take_profit=float(_value(position, "tp", 0)),
                timestamp_utc=_utc_from_seconds(_value(position, "time")),
                magic=int(_value(position, "magic", 0)),
                comment=str(_value(position, "comment", "")),
                ticket=int(_value(position, "ticket", _value(position, "identifier", 0)) or 0),
            )
            for position in positions
        )
        return tuple(
            position
            for position in normalized
            if (symbol is None or position.symbol == symbol)
            and (magic is None or position.magic == magic)
        )

    def read_deals(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        symbol: str | None = None,
        magic: int | None = None,
    ) -> tuple[Mt5Deal, ...]:
        """Read authoritative executed deal history through the MT5 boundary."""
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("deal history timestamps must be timezone-aware")
        if end_utc <= start_utc:
            raise ValueError("deal history interval must have a positive duration")
        api = self._require_connection()
        deals = api.history_deals_get(
            start_utc.astimezone(timezone.utc), end_utc.astimezone(timezone.utc)
        )
        if deals is None:
            raise Mt5ReadError(f"deal history query failed: {_last_error(api)}")
        buy_type = getattr(api, "DEAL_TYPE_BUY", 0)
        entry_in = getattr(api, "DEAL_ENTRY_IN", 0)
        entry_out = getattr(api, "DEAL_ENTRY_OUT", 1)
        entry_out_by = getattr(api, "DEAL_ENTRY_OUT_BY", 2)
        reason_names = {}
        for name, label in (("DEAL_REASON_TP", "TP"), ("DEAL_REASON_SL", "SL")):
            value = getattr(api, name, None)
            if value is not None:
                reason_names[int(value)] = label
        normalized = []
        for deal in deals:
            deal_symbol = str(_value(deal, "symbol", ""))
            deal_magic = int(_value(deal, "magic", 0) or 0)
            if symbol is not None and deal_symbol != symbol:
                continue
            if magic is not None and deal_magic != magic:
                continue
            raw_entry = _value(deal, "entry", -1)
            entry_type = (
                "IN" if raw_entry == entry_in
                else "OUT" if raw_entry == entry_out
                else "OUT_BY" if raw_entry == entry_out_by
                else str(raw_entry)
            )
            raw_reason = _value(deal, "reason", -1)
            normalized.append(
                Mt5Deal(
                    ticket=int(_value(deal, "ticket", 0) or 0),
                    order_id=int(_value(deal, "order", 0) or 0),
                    position_id=int(_value(deal, "position_id", 0) or 0),
                    symbol=deal_symbol,
                    side="LONG" if _value(deal, "type", buy_type) == buy_type else "SHORT",
                    entry_type=entry_type,
                    volume=float(_value(deal, "volume", 0) or 0),
                    price=float(_value(deal, "price", 0) or 0),
                    timestamp_utc=_utc_from_seconds(_value(deal, "time")),
                    profit=float(_value(deal, "profit", 0) or 0),
                    swap=float(_value(deal, "swap", 0) or 0),
                    commission=float(_value(deal, "commission", 0) or 0),
                    fee=float(_value(deal, "fee", 0) or 0),
                    magic=deal_magic,
                    reason=reason_names.get(int(raw_reason), str(raw_reason)),
                    comment=str(_value(deal, "comment", "")),
                )
            )
        return tuple(sorted(normalized, key=lambda deal: (deal.timestamp_utc, deal.ticket)))

    def execute_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        *,
        target_points: float = 50,
        stop_points: float = 25,
        magic: int = 91001,
        comment: str = "sn1per",
        deviation: int = 20,
        max_tick_age_seconds: float | None = None,
        now_utc: datetime | None = None,
        attach_stops: bool = True,
    ) -> "Mt5ExecutionResult":
        """Submit one normalized market request with attached TP and SL."""
        api = self._require_connection()
        capabilities = self._capabilities
        if (
            capabilities is None
            or not capabilities.trade_allowed
            or not capabilities.expert_advisors_allowed
        ):
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason="trading capability is unavailable"
            )
        if side not in ("LONG", "SHORT"):
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason="side must be LONG or SHORT"
            )
        if target_points <= 0 or stop_points <= 0 or quantity <= 0:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason="quantity and barriers must be positive"
            )
        try:
            symbol_info = next(
                (item for item in self.discover_instruments(symbol) if item.name == symbol), None
            )
        except Mt5Error as exc:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason=f"symbol capability query failed: {exc}"
            )
        if symbol_info is None or not symbol_info.trade_allowed:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason="symbol capability is invalid"
            )
        try:
            normalized_quantity = self._normalize_volume(quantity, symbol_info)
            tick = self.read_tick(symbol)
            market_reference = tick.ask if side == "LONG" else tick.bid
            entry = self._price(market_reference, symbol_info)
            target = entry + target_points if side == "LONG" else entry - target_points
            stop = entry - stop_points if side == "LONG" else entry + stop_points
            target = self._price(target, symbol_info) if attach_stops else None
            stop = self._price(stop, symbol_info) if attach_stops else None
        except (Mt5Error, ValueError) as exc:
            return Mt5ExecutionResult.rejected(symbol=symbol, side=side, reason=str(exc))
        filling_mode = self._resolve_filling_mode(api, symbol_info.filling_mode)
        diagnostics = self._stop_diagnostics(
            symbol_info,
            tick,
            side=side,
            requested_entry=market_reference,
            entry=entry,
            target=target,
            stop=stop,
            target_points=target_points,
            stop_points=stop_points,
        )
        quote_error = self._quote_error(tick)
        if quote_error is not None:
            diagnostics["quote_error"] = quote_error
            return Mt5ExecutionResult.rejected(
                symbol=symbol,
                side=side,
                reason=quote_error,
                quantity=normalized_quantity,
                entry=entry,
                target=target,
                stop=stop,
                filling_mode=filling_mode,
                diagnostic_code="INVALID_QUOTE",
                diagnostics=diagnostics,
            )
        reference_now = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        tick_age = (reference_now - tick.timestamp_utc.astimezone(timezone.utc)).total_seconds()
        diagnostics["tick_age_seconds"] = tick_age
        if max_tick_age_seconds is not None and tick_age > max_tick_age_seconds:
            return Mt5ExecutionResult.rejected(
                symbol=symbol,
                side=side,
                reason="INVALID_STOPS_STALE_PRICE",
                quantity=normalized_quantity,
                entry=entry,
                target=target,
                stop=stop,
                filling_mode=filling_mode,
                diagnostic_code="INVALID_STOPS_STALE_PRICE",
                diagnostics=diagnostics,
            )
        diagnostics["filling_mode"] = filling_mode
        request = {
            "action": getattr(api, "TRADE_ACTION_DEAL", 1),
            "symbol": symbol,
            "volume": normalized_quantity,
            "type": (
                getattr(api, "ORDER_TYPE_BUY", 0)
                if side == "LONG"
                else getattr(api, "ORDER_TYPE_SELL", 1)
            ),
            "price": entry,
            "sl": stop,
            "tp": target,
            "deviation": deviation,
            "magic": magic,
            "comment": comment,
            "type_time": getattr(api, "ORDER_TIME_GTC", 0),
            "type_filling": filling_mode,
        }
        # MT5 rejects explicit ``None`` values for optional stop fields.  In
        # POST_FILL_STOPS mode the entry must be submitted unprotected, so
        # leave SL/TP out of the wire request entirely and attach them only
        # after the authoritative fill is reconciled.
        if not attach_stops:
            request.pop("sl", None)
            request.pop("tp", None)
        diagnostics["order_check_request"] = dict(request)
        diagnostics["order_send_request"] = dict(request)
        invalid_code = self._invalid_stop_code(diagnostics, side) if attach_stops else None
        if invalid_code is not None:
            return Mt5ExecutionResult.rejected(
                symbol=symbol,
                side=side,
                reason=invalid_code,
                quantity=normalized_quantity,
                entry=entry,
                target=target,
                stop=stop,
                filling_mode=filling_mode,
                diagnostic_code=invalid_code,
                diagnostics=diagnostics,
            )
        order_check = getattr(api, "order_check", None)
        if callable(order_check):
            diagnostics["order_check_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
            try:
                check_response = order_check(request)
            except (OSError, RuntimeError) as exc:
                return Mt5ExecutionResult.rejected(
                    symbol=symbol,
                    side=side,
                    reason=f"order check failed: {exc}",
                    quantity=normalized_quantity,
                    entry=entry,
                    target=target,
                    stop=stop,
                    filling_mode=request["type_filling"],
                    order_check_attempted=True,
                    order_check_result="ERROR",
                    diagnostic_code="INVALID_STOPS_BROKER_CHECK",
                    diagnostics=diagnostics,
                )
            if check_response is None:
                return Mt5ExecutionResult.rejected(
                    symbol=symbol,
                    side=side,
                    reason=f"order check rejected: {_last_error(api)}",
                    quantity=normalized_quantity,
                    entry=entry,
                    target=target,
                    stop=stop,
                    filling_mode=request["type_filling"],
                    order_check_attempted=True,
                    order_check_result="REJECTED",
                    diagnostic_code="INVALID_STOPS_BROKER_CHECK",
                    diagnostics=diagnostics,
                )
            check_retcode = int(_value(check_response, "retcode", -1))
            check_comment = str(_value(check_response, "comment", "order check rejected"))
            diagnostics["order_check_retcode"] = check_retcode
            diagnostics["order_check_comment"] = check_comment
            diagnostics["mt5_last_error"] = _last_error(api)
            check_success = is_order_check_success(check_response, api)
            if not check_success:
                return Mt5ExecutionResult(
                    status="REJECTED",
                    symbol=symbol,
                    side=side,
                    reason=f"order check rejected: {check_comment}",
                    quantity=normalized_quantity,
                    entry_price=entry,
                    target_price=target,
                    stop_price=stop,
                    retcode=check_retcode,
                    filling_mode=request["type_filling"],
                    order_check_attempted=True,
                    order_check_retcode=check_retcode,
                    order_check_comment=check_comment,
                    order_check_result="REJECTED",
                    diagnostic_code="INVALID_STOPS_BROKER_CHECK",
                    diagnostics=diagnostics,
                )
            check_result = "SUCCESS"
        else:
            check_attempted = False
            check_retcode = None
            check_comment = None
            check_result = "UNAVAILABLE"
        if callable(order_check):
            check_attempted = True
        try:
            pre_send_tick = self.read_tick(symbol)
        except Mt5Error as exc:
            diagnostics["pre_send_tick_error"] = str(exc)
            return Mt5ExecutionResult.rejected(
                symbol=symbol,
                side=side,
                reason="INVALID_STOPS_STALE_PRICE",
                quantity=normalized_quantity,
                entry=entry,
                target=target,
                stop=stop,
                filling_mode=filling_mode,
                order_check_attempted=check_attempted,
                order_check_retcode=check_retcode,
                order_check_comment=check_comment,
                order_check_result=check_result,
                diagnostic_code="INVALID_STOPS_STALE_PRICE",
                diagnostics=diagnostics,
            )
        diagnostics.update(
            {
                "pre_send_tick_timestamp_utc": pre_send_tick.timestamp_utc.isoformat(),
                "pre_send_bid": pre_send_tick.bid,
                "pre_send_ask": pre_send_tick.ask,
            }
        )
        if (pre_send_tick.bid, pre_send_tick.ask) != (tick.bid, tick.ask):
            diagnostics["stale_price_reason"] = "quote changed after order_check"
            return Mt5ExecutionResult.rejected(
                symbol=symbol,
                side=side,
                reason="INVALID_STOPS_STALE_PRICE",
                quantity=normalized_quantity,
                entry=entry,
                target=target,
                stop=stop,
                filling_mode=filling_mode,
                order_check_attempted=check_attempted,
                order_check_retcode=check_retcode,
                order_check_comment=check_comment,
                order_check_result=check_result,
                diagnostic_code="INVALID_STOPS_STALE_PRICE",
                diagnostics=diagnostics,
            )
        try:
            diagnostics["order_send_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
            response = api.order_send(request)
        except (OSError, RuntimeError) as exc:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason=f"order submission failed: {exc}",
                quantity=normalized_quantity, entry=entry, target=target, stop=stop,
                filling_mode=request["type_filling"],
                order_check_retcode=check_retcode,
                order_check_comment=check_comment,
                order_check_attempted=check_attempted,
                order_check_result=check_result,
                submission_attempted=True,
                diagnostic_code=(
                    "INVALID_STOPS_BROKER_CHECK"
                    if "stop" in str(exc).lower()
                    else None
                ),
                diagnostics=diagnostics,
            )
        if response is None:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason=f"order rejected: {_last_error(api)}",
                quantity=normalized_quantity, entry=entry, target=target, stop=stop,
                filling_mode=request["type_filling"],
                order_check_retcode=check_retcode,
                order_check_comment=check_comment,
                order_check_attempted=check_attempted,
                order_check_result=check_result,
                submission_result="NO_RESPONSE",
                submission_attempted=True,
                diagnostic_code="INVALID_STOPS_BROKER_CHECK",
                diagnostics=diagnostics,
            )
        retcode = int(_value(response, "retcode", -1))
        accepted = is_order_send_success(response, api)
        submission_comment = str(
            _value(response, "comment", "accepted" if accepted else "order rejected")
        )
        diagnostics["submission_retcode"] = retcode
        diagnostics["submission_comment"] = submission_comment
        diagnostics["mt5_last_error"] = _last_error(api)
        return Mt5ExecutionResult(
            status="ACCEPTED" if accepted else "REJECTED",
            symbol=symbol,
            side=side,
            reason=submission_comment,
            quantity=normalized_quantity,
            entry_price=entry,
            target_price=target,
            stop_price=stop,
            retcode=retcode,
            order_id=int(_value(response, "order", 0) or 0),
            deal_id=int(_value(response, "deal", 0) or 0),
            filling_mode=request["type_filling"],
            order_check_attempted=check_attempted,
            order_check_retcode=check_retcode,
            order_check_comment=check_comment,
            order_check_result=check_result,
            submission_retcode=retcode,
            submission_comment=submission_comment,
            submission_result="ACCEPTED" if accepted else "REJECTED",
            submission_attempted=True,
            diagnostic_code=(
                "INVALID_STOPS_EXECUTION_SLIPPAGE_RISK"
                if not accepted and "stop" in submission_comment.lower()
                else None
            ),
            diagnostics=diagnostics,
        )

    def modify_position_stops(
        self,
        symbol: str,
        position_id: int,
        side: str,
        actual_fill_price: float,
        *,
        target_points: float = 50,
        stop_points: float = 25,
        magic: int = 91001,
        comment: str = "sn1per",
    ) -> Mt5ExecutionResult:
        """Attach fixed protective distances to an authoritative filled price."""
        api = self._require_connection()
        symbol_info = next(
            (item for item in self.discover_instruments(symbol) if item.name == symbol), None
        )
        if symbol_info is None or not symbol_info.trade_allowed:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason="symbol capability is invalid",
                diagnostic_code="INVALID_STOPS_BROKER_CHECK",
            )
        target_raw = (
            actual_fill_price + target_points
            if side == "LONG"
            else actual_fill_price - target_points
        )
        stop_raw = (
            actual_fill_price - stop_points
            if side == "LONG"
            else actual_fill_price + stop_points
        )
        target = self._price(target_raw, symbol_info)
        stop = self._price(stop_raw, symbol_info)
        tick = self.read_tick(symbol)
        diagnostics = self._stop_diagnostics(
            symbol_info,
            tick,
            side=side,
            requested_entry=actual_fill_price,
            entry=actual_fill_price,
            target=target,
            stop=stop,
            target_points=target_points,
            stop_points=stop_points,
        )
        diagnostics["actual_fill_price"] = actual_fill_price
        diagnostics["filling_mode"] = None
        quote_error = self._quote_error(tick)
        if quote_error is not None:
            diagnostics["quote_error"] = quote_error
            return Mt5ExecutionResult.rejected(
                symbol=symbol,
                side=side,
                reason=quote_error,
                entry=actual_fill_price,
                target=target,
                stop=stop,
                diagnostic_code="INVALID_QUOTE",
                diagnostics=diagnostics,
            )
        code = self._invalid_stop_code(diagnostics, side)
        if code is not None:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason=code,
                entry=actual_fill_price, target=target, stop=stop,
                diagnostic_code=code, diagnostics=diagnostics,
            )
        request = {
            "action": getattr(api, "TRADE_ACTION_SLTP", 6),
            "symbol": symbol,
            "position": int(position_id),
            "sl": stop,
            "tp": target,
            "magic": magic,
            "comment": comment,
        }
        diagnostics["protection_request"] = dict(request)
        diagnostics["protection_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        response = api.order_send(request)
        if response is None:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=side, reason=f"protection rejected: {_last_error(api)}",
                entry=actual_fill_price, target=target, stop=stop,
                submission_attempted=True,
                diagnostic_code="INVALID_STOPS_BROKER_CHECK",
                diagnostics=diagnostics,
            )
        retcode = int(_value(response, "retcode", -1))
        comment_text = str(_value(response, "comment", "protection rejected"))
        diagnostics["submission_retcode"] = retcode
        diagnostics["submission_comment"] = comment_text
        accepted = is_order_send_success(response, api)
        return Mt5ExecutionResult(
            status="ACCEPTED" if accepted else "REJECTED",
            symbol=symbol,
            side=side,
            reason=comment_text,
            entry_price=actual_fill_price,
            target_price=target,
            stop_price=stop,
            retcode=retcode,
            order_id=int(_value(response, "order", 0) or 0),
            deal_id=int(_value(response, "deal", 0) or 0),
            submission_retcode=retcode,
            submission_comment=comment_text,
            submission_result="ACCEPTED" if accepted else "REJECTED",
            submission_attempted=True,
            diagnostic_code=None if accepted else "INVALID_STOPS_BROKER_CHECK",
            diagnostics=diagnostics,
        )

    def close_position(
        self, symbol: str, position_id: int, side: str, quantity: float, *, magic: int = 91001
    ) -> Mt5ExecutionResult:
        """Emergency close at the current opposite-side market price."""
        api = self._require_connection()
        tick = self.read_tick(symbol)
        close_side = "SHORT" if side == "LONG" else "LONG"
        order_type = (
            getattr(api, "ORDER_TYPE_SELL", 1)
            if side == "LONG"
            else getattr(api, "ORDER_TYPE_BUY", 0)
        )
        quote_error = self._quote_error(tick)
        price = tick.bid if side == "LONG" else tick.ask
        if quote_error is not None:
            # Keep the fail-closed close attempt, but never use a crossed
            # bid/ask as the requested exit price.  ``last`` is the only
            # usable fallback exposed by MT5 for a malformed quote.
            price = tick.last
        request = {
            "action": getattr(api, "TRADE_ACTION_DEAL", 1),
            "symbol": symbol,
            "position": int(position_id),
            "volume": quantity,
            "type": order_type,
            "price": price,
            "deviation": 20,
            "magic": magic,
            "comment": "sn1per-emergency-close",
            "type_time": getattr(api, "ORDER_TIME_GTC", 0),
            "type_filling": self._resolve_filling_mode(api, 0),
        }
        diagnostics = {
            "close_request": dict(request),
            "close_tick_timestamp_utc": tick.timestamp_utc.isoformat(),
            "close_bid": tick.bid,
            "close_ask": tick.ask,
            "close_last": tick.last,
        }
        if quote_error is not None:
            diagnostics["quote_error"] = quote_error
            diagnostics["close_price_fallback"] = "last"
        response = api.order_send(request)
        if response is None:
            return Mt5ExecutionResult.rejected(
                symbol=symbol, side=close_side,
                reason=f"emergency close failed: {_last_error(api)}",
                submission_attempted=True,
                diagnostic_code="EMERGENCY_CLOSE_FAILED",
                diagnostics=diagnostics,
            )
        retcode = int(_value(response, "retcode", -1))
        accepted = is_order_send_success(response, api)
        return Mt5ExecutionResult(
            status="ACCEPTED" if accepted else "REJECTED",
            symbol=symbol, side=close_side,
            reason=str(_value(response, "comment", "emergency close rejected")),
            quantity=quantity, entry_price=price, retcode=retcode,
            order_id=int(_value(response, "order", 0) or 0),
            deal_id=int(_value(response, "deal", 0) or 0),
            submission_retcode=retcode,
            submission_comment=str(_value(response, "comment", "")),
            submission_result="ACCEPTED" if accepted else "REJECTED",
            submission_attempted=True,
            diagnostic_code=None if accepted else "EMERGENCY_CLOSE_FAILED",
            diagnostics=diagnostics,
        )

    @staticmethod
    def _resolve_filling_mode(api: Any, advertised_mode: int) -> int:
        """Convert SYMBOL_FILLING_* flags to an ORDER_FILLING_* request value."""
        symbol_fok = int(getattr(api, "SYMBOL_FILLING_FOK", 1))
        symbol_ioc = int(getattr(api, "SYMBOL_FILLING_IOC", 2))
        order_fok = int(getattr(api, "ORDER_FILLING_FOK", 0))
        order_ioc = int(getattr(api, "ORDER_FILLING_IOC", 1))
        order_return = int(getattr(api, "ORDER_FILLING_RETURN", 2))
        if advertised_mode & symbol_ioc:
            return order_ioc
        if advertised_mode & symbol_fok:
            return order_fok
        return order_return

    @staticmethod
    def _normalize_volume(quantity: float, symbol: SymbolCapabilities) -> float:
        import math

        if (
            symbol.volume_min <= 0
            or symbol.volume_max < symbol.volume_min
            or symbol.volume_step <= 0
        ):
            raise Mt5ExecutionError("symbol volume constraints are invalid")
        if quantity < symbol.volume_min - 1e-9 or quantity > symbol.volume_max + 1e-9:
            raise Mt5ExecutionError("quantity is outside symbol volume limits")
        steps = math.floor((quantity - symbol.volume_min) / symbol.volume_step + 1e-9)
        normalized = symbol.volume_min + steps * symbol.volume_step
        if normalized <= 0 or normalized > symbol.volume_max + 1e-9:
            raise Mt5ExecutionError("quantity cannot be normalized to symbol volume step")
        return round(normalized, 8)

    @staticmethod
    def _price(value: float, symbol: SymbolCapabilities) -> float:
        if symbol.tick_size <= 0 or symbol.digits < 0:
            raise Mt5ExecutionError("symbol price constraints are invalid")
        tick = Decimal(str(symbol.tick_size))
        aligned = (Decimal(str(value)) / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        return round(float(aligned * tick), symbol.digits)

    @staticmethod
    def _quote_error(tick: Mt5Tick) -> str | None:
        """Reject non-positive, non-finite, or crossed market quotes."""
        import math

        if not all(math.isfinite(value) for value in (tick.bid, tick.ask)):
            return "market quote is not finite"
        if tick.bid <= 0 or tick.ask <= 0:
            return "market quote is not positive"
        if tick.ask < tick.bid:
            return "market quote is crossed"
        return None

    @staticmethod
    def _stop_diagnostics(
        symbol: SymbolCapabilities,
        tick: Mt5Tick,
        *,
        side: str,
        requested_entry: float,
        entry: float,
        target: float | None,
        stop: float | None,
        target_points: float,
        stop_points: float,
    ) -> dict[str, Any]:
        point_size = symbol.point_size or 10 ** (-symbol.digits)
        tick_size = symbol.tick_size
        target_distance = abs(target - entry) if target is not None else None
        stop_distance = abs(stop - entry) if stop is not None else None
        return {
            "tick_timestamp_utc": tick.timestamp_utc.isoformat(),
            "bid": tick.bid,
            "ask": tick.ask,
            "side": side,
            "requested_entry": requested_entry,
            "market_reference_price": tick.ask if side == "LONG" else tick.bid,
            "entry_price": entry,
            "target_price": target,
            "stop_price": stop,
            "digits": symbol.digits,
            "tick_size": tick_size,
            "point_size": point_size,
            "trade_stops_level": symbol.trade_stops_level,
            "trade_freeze_level": symbol.trade_freeze_level,
            "spread": tick.ask - tick.bid,
            "target_distance_price": target_distance,
            "stop_distance_price": stop_distance,
            "target_distance_points": (
                target_distance / point_size if target_distance is not None else None
            ),
            "stop_distance_points": (
                stop_distance / point_size if stop_distance is not None else None
            ),
            "target_distance_ticks": (
                target_distance / tick_size if target_distance is not None else None
            ),
            "stop_distance_ticks": stop_distance / tick_size if stop_distance is not None else None,
            "requested_target_points": target_points,
            "requested_stop_points": stop_points,
            "filling_mode": None,
        }

    @staticmethod
    def _invalid_stop_code(diagnostics: dict[str, Any], side: str) -> str | None:
        entry = float(diagnostics["entry_price"])
        target = float(diagnostics["target_price"])
        stop = float(diagnostics["stop_price"])
        if (side == "LONG" and (target <= entry or stop >= entry)) or (
            side == "SHORT" and (target >= entry or stop <= entry)
        ):
            return "INVALID_STOPS_SIDE_GEOMETRY"
        tick_size = float(diagnostics["tick_size"])
        for name in ("entry_price", "target_price", "stop_price"):
            value = float(diagnostics[name])
            if abs(value / tick_size - round(value / tick_size)) > 1e-8:
                return "INVALID_STOPS_TICK_ALIGNMENT"
        point_size = float(diagnostics["point_size"])
        stops_distance = float(diagnostics["trade_stops_level"]) * point_size
        freeze_distance = float(diagnostics["trade_freeze_level"]) * point_size
        if min(
            float(diagnostics["target_distance_price"]),
            float(diagnostics["stop_distance_price"]),
        ) < stops_distance - 1e-9:
            return "INVALID_STOPS_MIN_DISTANCE"
        if min(
            float(diagnostics["target_distance_price"]),
            float(diagnostics["stop_distance_price"]),
        ) < freeze_distance - 1e-9:
            return "INVALID_STOPS_FREEZE_DISTANCE"
        return None

    def _normalize_symbol(self, symbol: Any) -> SymbolCapabilities:
        api = self.api
        disabled = getattr(api, "SYMBOL_TRADE_MODE_DISABLED", 0)
        name = str(_value(symbol, "name", ""))
        return SymbolCapabilities(
            name=name,
            visible=bool(_value(symbol, "visible", False)),
            trade_allowed=_value(symbol, "trade_mode", disabled) != disabled,
            tick_size=float(_value(symbol, "trade_tick_size", 0)),
            digits=int(_value(symbol, "digits", 0)),
            volume_min=float(_value(symbol, "volume_min", 0)),
            volume_max=float(_value(symbol, "volume_max", 0)),
            volume_step=float(_value(symbol, "volume_step", 0)),
            filling_mode=int(_value(symbol, "filling_mode", 0)),
            expiration_time_utc=_optional_utc(_value(symbol, "expiration_time")),
            start_time_utc=_optional_utc(_value(symbol, "start_time")),
            trade_stops_level=int(_value(symbol, "trade_stops_level", 0) or 0),
            trade_freeze_level=int(_value(symbol, "trade_freeze_level", 0) or 0),
            point_size=float(_value(symbol, "point", 0.0) or 0.0),
        )

    def _select_symbol(self, symbol: str) -> None:
        api = self.api
        if not api.symbol_select(symbol, True):
            raise Mt5ReadError(f"could not select symbol {symbol}: {_last_error(api)}")


_FUTURES_MONTHS = {code: index for index, code in enumerate("FGHJKMNQUVXZ", start=1)}


def _dated_contract_key(root: str, name: str) -> tuple[int, int] | None:
    pattern = rf"{re.escape(root.strip().upper())}([FGHJKMNQUVXZ])(\d{{2}})"
    match = re.fullmatch(pattern, name.upper())
    if match is None:
        return None
    month = _FUTURES_MONTHS[match.group(1)]
    year = 2000 + int(match.group(2))
    return year, month


def _valid_market_capability(symbol: SymbolCapabilities) -> bool:
    return (
        bool(getattr(symbol, "visible", True))
        and bool(getattr(symbol, "trade_allowed", False))
        and math.isfinite(float(getattr(symbol, "tick_size", 1)))
        and float(getattr(symbol, "tick_size", 1)) > 0
        and float(getattr(symbol, "volume_min", 1)) > 0
        and float(getattr(symbol, "volume_max", 1)) >= float(getattr(symbol, "volume_min", 1))
        and float(getattr(symbol, "volume_step", 1)) > 0
    )


def select_instrument(
    adapter: Mt5Adapter,
    root: str,
    symbols: tuple[SymbolCapabilities, ...] | None = None,
    *,
    now_utc: datetime | None = None,
) -> SymbolSelection:
    """Choose the current tradable dated contract, with a deterministic alias fallback."""
    requested_root = root.strip().upper()
    if not requested_root:
        raise ValueError("instrument root must not be empty")
    now = now_utc or datetime.now(timezone.utc)
    discovered = symbols if symbols is not None else adapter.discover_instruments(requested_root)
    capable = tuple(symbol for symbol in discovered if _valid_market_capability(symbol))
    dated: list[tuple[SymbolCapabilities, tuple[int, int], datetime | None]] = []
    aliases: list[SymbolCapabilities] = []
    for symbol in capable:
        contract_key = _dated_contract_key(requested_root, symbol.name)
        if contract_key is None:
            aliases.append(symbol)
            continue
        expiry = getattr(symbol, "expiration_time_utc", None)
        if expiry is not None and expiry <= now:
            continue
        if expiry is None and contract_key < (now.year, now.month):
            continue
        dated.append((symbol, contract_key, expiry))

    if dated:
        dated.sort(
            key=lambda item: (
                item[2] or datetime(*item[1], 1, tzinfo=timezone.utc),
                item[1],
                item[0].name,
            )
        )
        ordered = [(item[0], "nearest non-expired dated contract") for item in dated]
    else:
        ordered = [
            (symbol, "deterministic tradable continuous/alias fallback")
            for symbol in sorted(aliases, key=lambda item: item.name)
        ]

    last_error: Mt5Error | None = None
    for candidate, rationale in ordered:
        try:
            tick = adapter.read_tick(candidate.name)
        except Mt5Error as exc:
            last_error = exc
            continue
        if not (
            math.isfinite(tick.bid)
            and math.isfinite(tick.ask)
            and tick.bid > 0
            and tick.ask >= tick.bid
        ):
            last_error = Mt5ReadError(f"invalid current market tick for {candidate.name}")
            continue
        metadata = (
            "expiration metadata"
            if getattr(candidate, "expiration_time_utc", None) is not None
            else "contract month fallback"
        )
        return SymbolSelection(candidate, tick, f"{rationale} using {metadata}")
    detail = f": {last_error}" if last_error else ""
    raise Mt5Error(
        f"no eligible tradable symbol has a valid current tick for {requested_root!r}{detail}"
    )
