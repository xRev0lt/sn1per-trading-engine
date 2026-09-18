"""Market data normalization and recording."""

from .calendar import (
    B3WinTradingCalendar,
    MarketSessionResolution,
    WinCalendarRule,
    apply_market_session,
)
from .recorder import RecordingError, RecordingMetadata, TickRecorder, tick_to_market_event
from .session_context import (
    HistoricalSessionContext,
    SessionContextCoverage,
    SessionContextManifestError,
    attach_session_context,
    audit_session_context_coverage,
    load_session_context_manifest,
)
from .source import MarketSourceError, recorded_events

__all__ = [
    "HistoricalSessionContext",
    "B3WinTradingCalendar",
    "MarketSessionResolution",
    "WinCalendarRule",
    "apply_market_session",
    "MarketSourceError",
    "RecordingError",
    "RecordingMetadata",
    "SessionContextCoverage",
    "SessionContextManifestError",
    "TickRecorder",
    "attach_session_context",
    "audit_session_context_coverage",
    "load_session_context_manifest",
    "recorded_events",
    "tick_to_market_event",
]
