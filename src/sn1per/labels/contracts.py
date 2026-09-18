"""Stable V0 label contract."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

LABEL_SCHEMA_VERSION = "labels-v0"


class LabelSide(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"


class LabelOutcome(StrEnum):
    TP = "TP"
    SL = "SL"
    UNRESOLVED = "UNRESOLVED"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True, slots=True)
class OpportunityLabel:
    label_schema_version: str
    timestamp_utc: datetime
    side: LabelSide
    entry_price: float
    target_price: float
    stop_price: float
    outcome: LabelOutcome
    outcome_timestamp_utc: datetime | None
    time_to_outcome_seconds: float | None
    source_sequence: int | None
    symbol_context: str | None
    session_id: str | None = None
