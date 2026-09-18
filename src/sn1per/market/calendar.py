"""Explicit exchange-session rules for market-semantic intraday context."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

from ..domain import MarketEvent

B3_WIN_TIMEZONE = "America/Sao_Paulo"
B3_WIN_REGULAR_SOURCE = (
    "https://www.b3.com.br/pt_br/solucoes/plataformas/puma-trading-system/"
    "para-participantes-e-traders/horario-de-negociacao/derivativos/indices/"
)
B3_WIN_CALENDAR_SOURCE = (
    "https://www.b3.com.br/pt_br/solucoes/plataformas/puma-trading-system/"
    "para-participantes-e-traders/calendario-de-negociacao/"
)
_WIN_SYMBOL = re.compile(r"^WIN([FGHJKMNQUVXZ])(\d{2})$", re.IGNORECASE)
_MONTHS = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}


@dataclass(frozen=True, slots=True)
class WinCalendarRule:
    """Versioned, explicit rules published for one calendar year."""

    year: int
    rule_version: str
    regular_open: time = time(9, 0)
    regular_close: time = time(18, 25)
    holidays: frozenset[date] = frozenset()
    date_overrides: dict[date, tuple[time, time, str]] = field(default_factory=dict)
    maturity_dates: dict[str, date] = field(default_factory=dict)
    expiry_close: time = time(17, 0)
    source: str = B3_WIN_REGULAR_SOURCE
    calendar_source: str = B3_WIN_CALENDAR_SOURCE


@dataclass(frozen=True, slots=True)
class MarketSessionResolution:
    symbol: str
    session_id: str
    trading_date_local: date
    session_open_utc: datetime
    session_close_utc: datetime
    timezone: str
    source: str
    provenance: str
    exception: str | None = None

    def __post_init__(self) -> None:
        if self.session_open_utc.tzinfo is None or self.session_close_utc.tzinfo is None:
            raise ValueError("market session bounds must be timezone-aware")
        if self.session_close_utc <= self.session_open_utc:
            raise ValueError("market session close must be after open")

    def contains(self, timestamp_utc: datetime) -> bool:
        timestamp = timestamp_utc.astimezone(timezone.utc)
        return self.session_open_utc <= timestamp <= self.session_close_utc


def _utc(local_date: date, value: time, zone: ZoneInfo) -> datetime:
    return datetime.combine(local_date, value, tzinfo=zone).astimezone(timezone.utc)


def _default_2026_rule() -> WinCalendarRule:
    # Explicit calendar inputs are intentionally versioned.  Future B3 changes
    # require a new rule instead of silently inheriting stale hours.
    holidays = frozenset(
        date(2026, month, day)
        for month, day in (
            (1, 1),
            (2, 16),
            (2, 17),
            (4, 3),
            (4, 21),
            (5, 1),
            (6, 4),
            (9, 7),
            (10, 12),
            (11, 2),
            (11, 20),
            (12, 25),
        )
    )
    return WinCalendarRule(
        year=2026,
        rule_version="B3-WIN-2026-OC043-2025-CALENDAR",
        holidays=holidays,
        # WINV26 expires on the official B3 maturity date.
        maturity_dates={"WINV26": date(2026, 10, 14)},
    )


class B3WinTradingCalendar:
    """Resolve WIN economic sessions from explicit B3 rules, never from ticks."""

    def __init__(self, rules: dict[int, WinCalendarRule] | None = None) -> None:
        self._rules = dict(rules or {2026: _default_2026_rule()})

    def resolve(self, symbol: str, timestamp_utc: datetime) -> MarketSessionResolution | None:
        if timestamp_utc.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware")
        match = _WIN_SYMBOL.fullmatch(symbol.upper())
        if match is None:
            return None
        local_zone = ZoneInfo(B3_WIN_TIMEZONE)
        local_date = timestamp_utc.astimezone(local_zone).date()
        rule = self._rules.get(local_date.year)
        if rule is None or local_date.weekday() >= 5 or local_date in rule.holidays:
            return None
        opened, closed, exception = rule.date_overrides.get(
            local_date, (rule.regular_open, rule.regular_close, "REGULAR")
        )
        contract = symbol.upper()
        if rule.maturity_dates.get(contract) == local_date:
            closed = rule.expiry_close
            exception = "EXPIRY"
        open_utc = _utc(local_date, opened, local_zone)
        close_utc = _utc(local_date, closed, local_zone)
        provenance = (
            f"rule_version={rule.rule_version};calendar_date={local_date.isoformat()};"
            f"timezone={B3_WIN_TIMEZONE};regular_source={rule.source};"
            f"calendar_source={rule.calendar_source};exception={exception}"
        )
        return MarketSessionResolution(
            symbol=symbol,
            session_id=f"B3:{contract}:{local_date.isoformat()}:REGULAR",
            trading_date_local=local_date,
            session_open_utc=open_utc,
            session_close_utc=close_utc,
            timezone=B3_WIN_TIMEZONE,
            source="B3_OFFICIAL_MARKET_TRADING_SESSION",
            provenance=provenance,
            exception=None if exception == "REGULAR" else exception,
        )


def apply_market_session(event: MarketEvent, resolution: MarketSessionResolution) -> MarketEvent:
    """Return a derived event with market context canonicalized; raw event is unchanged."""
    broker_open = event.broker_session_open_utc or event.session_open_utc
    broker_close = event.broker_session_close_utc or event.session_close_utc
    broker_id = event.broker_session_id or event.session_id
    broker_source = event.broker_session_source or event.session_source
    broker_provenance = event.broker_session_provenance or event.session_provenance
    flags = set(event.flags)
    if (broker_open, broker_close) != (resolution.session_open_utc, resolution.session_close_utc):
        flags.add("session_semantics:broker_market_divergence")
    return replace(
        event,
        flags=frozenset(flags),
        session_open_utc=resolution.session_open_utc,
        session_close_utc=resolution.session_close_utc,
        session_id=resolution.session_id,
        session_source=resolution.source,
        session_provenance=resolution.provenance,
        session_quality_flags=frozenset(),
        broker_session_open_utc=broker_open,
        broker_session_close_utc=broker_close,
        broker_session_id=broker_id,
        broker_session_source=broker_source,
        broker_session_provenance=broker_provenance,
        market_session_open_utc=resolution.session_open_utc,
        market_session_close_utc=resolution.session_close_utc,
        market_session_id=resolution.session_id,
        market_session_source=resolution.source,
        market_session_provenance=resolution.provenance,
    )
