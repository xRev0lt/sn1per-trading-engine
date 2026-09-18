"""Auditable historical session-context manifests and coverage diagnostics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..domain import MarketEvent

SESSION_CONTEXT_SCHEMA_VERSION = "session-context-v1"


class SessionContextManifestError(ValueError):
    """Raised when historical session context is not explicit and auditable."""


@dataclass(frozen=True, slots=True)
class HistoricalSessionContext:
    """Authoritative boundaries for one identified historical session."""

    session_id: str
    symbol: str
    session_open_utc: datetime
    session_close_utc: datetime
    source: str
    provenance: str

    def __post_init__(self) -> None:
        if not self.session_id.strip() or not self.symbol.strip():
            raise SessionContextManifestError("session_id and symbol must not be empty")
        if not self.source.strip() or not self.provenance.strip():
            raise SessionContextManifestError("source and provenance must not be empty")
        for name in ("session_open_utc", "session_close_utc"):
            value = getattr(self, name)
            if value.tzinfo is None:
                raise SessionContextManifestError(f"{name} must be timezone-aware")
        opened = self.session_open_utc.astimezone(timezone.utc)
        closed = self.session_close_utc.astimezone(timezone.utc)
        if closed <= opened:
            raise SessionContextManifestError("session close must be after session open")

    @property
    def normalized_open_utc(self) -> datetime:
        return self.session_open_utc.astimezone(timezone.utc)

    @property
    def normalized_close_utc(self) -> datetime:
        return self.session_close_utc.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class CorruptJsonlLine:
    line_number: int
    sha256: str
    reason: str


@dataclass(frozen=True, slots=True)
class SessionContextCoverage:
    """Deterministic coverage result for one REAL market-event stream."""

    stream_path: Path
    real_sessions_found: int
    sessions_with_valid_context: int
    excluded_session_count: int
    excluded_session_ids: tuple[str, ...]
    missing_context_session_ids: tuple[str, ...]
    invalid_manifest_session_ids: tuple[str, ...]
    corrupt_lines: tuple[CorruptJsonlLine, ...]
    first_timestamp_utc: datetime | None
    last_timestamp_utc: datetime | None

    @property
    def coverage_percent(self) -> float:
        if not self.real_sessions_found:
            return 0.0
        return 100.0 * self.sessions_with_valid_context / self.real_sessions_found

    @property
    def ready(self) -> bool:
        return (
            self.real_sessions_found > 0
            and self.sessions_with_valid_context == self.real_sessions_found
            and not self.corrupt_lines
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_path": str(self.stream_path),
            "real_sessions_found": self.real_sessions_found,
            "sessions_with_valid_context": self.sessions_with_valid_context,
            "coverage_percent": self.coverage_percent,
            "excluded_session_count": self.excluded_session_count,
            "excluded_session_ids": list(self.excluded_session_ids),
            "missing_context_session_ids": list(self.missing_context_session_ids),
            "invalid_manifest_session_ids": list(self.invalid_manifest_session_ids),
            "corrupt_lines": [
                {"line_number": item.line_number, "sha256": item.sha256, "reason": item.reason}
                for item in self.corrupt_lines
            ],
            "first_timestamp_utc": (
                self.first_timestamp_utc.isoformat() if self.first_timestamp_utc else None
            ),
            "last_timestamp_utc": (
                self.last_timestamp_utc.isoformat() if self.last_timestamp_utc else None
            ),
            "ready_for_intraday_context_v1_experiment": self.ready,
        }


def load_session_context_manifest(path: str | Path) -> dict[str, HistoricalSessionContext]:
    """Load a JSON manifest; every entry must carry source provenance."""
    manifest_path = Path(path)
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SessionContextManifestError(f"could not read manifest: {manifest_path}") from exc
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != SESSION_CONTEXT_SCHEMA_VERSION
    ):
        raise SessionContextManifestError("unsupported session context manifest schema")
    entries = document.get("sessions")
    if not isinstance(entries, list) or not entries:
        raise SessionContextManifestError("manifest sessions must be a non-empty list")
    default_source = str(document.get("source", "")).strip()
    default_provenance = str(document.get("provenance", "")).strip()
    result: dict[str, HistoricalSessionContext] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise SessionContextManifestError("manifest session entries must be objects")
        try:
            context = HistoricalSessionContext(
                session_id=str(entry["session_id"]),
                symbol=str(entry["symbol"]),
                session_open_utc=_parse_utc(entry["session_open_utc"]),
                session_close_utc=_parse_utc(entry["session_close_utc"]),
                source=str(entry.get("source", default_source)),
                provenance=str(entry.get("provenance", default_provenance)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SessionContextManifestError("invalid session context manifest entry") from exc
        if context.session_id in result:
            raise SessionContextManifestError(f"duplicate session_id: {context.session_id}")
        result[context.session_id] = context
    return result


def audit_session_context_coverage(
    stream_path: str | Path,
    manifest_path: str | Path,
    *,
    excluded_dates: set[str] | frozenset[str] = frozenset(),
) -> SessionContextCoverage:
    """Audit REAL sessions without modifying or rewriting the source stream."""
    stream = Path(stream_path)
    manifest = load_session_context_manifest(manifest_path)
    sessions: dict[str, list[dict[str, Any]]] = {}
    excluded_sessions: set[str] = set()
    corrupt: list[CorruptJsonlLine] = []
    try:
        lines = stream.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError as exc:
        raise SessionContextManifestError(f"could not read event stream: {stream}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            corrupt.append(
                CorruptJsonlLine(
                    line_number,
                    hashlib.sha256(line.encode("utf-8")).hexdigest(),
                    f"invalid_json:{exc.msg}",
                )
            )
            continue
        if not isinstance(record, dict):
            corrupt.append(
                CorruptJsonlLine(
                    line_number,
                    hashlib.sha256(line.encode("utf-8")).hexdigest(),
                    "record_is_not_object",
                )
            )
            continue
        if record.get("origin") != "REAL":
            continue
        session_id = record.get("session_id")
        timestamp = record.get("timestamp_utc")
        if (
            not isinstance(session_id, str)
            or not session_id.strip()
            or not isinstance(timestamp, str)
        ):
            continue
        try:
            parsed = _parse_utc(timestamp)
        except ValueError:
            corrupt.append(
                CorruptJsonlLine(
                    line_number,
                    hashlib.sha256(line.encode("utf-8")).hexdigest(),
                    "invalid_timestamp_utc",
                )
            )
            continue
        if parsed.date().isoformat() in excluded_dates:
            excluded_sessions.add(session_id)
            continue
        sessions.setdefault(session_id, []).append(record)
    missing = sorted(session_id for session_id in sessions if session_id not in manifest)
    invalid: list[str] = []
    covered = 0
    for session_id, records in sessions.items():
        context = manifest.get(session_id)
        if context is None:
            continue
        symbols = {
            str(record.get("symbol") or record.get("symbol_context") or "")
            for record in records
        }
        if symbols != {context.symbol}:
            invalid.append(session_id)
            continue
        timestamps = [_parse_utc(record["timestamp_utc"]) for record in records]
        if any(
            timestamp < context.normalized_open_utc
            or timestamp > context.normalized_close_utc
            for timestamp in timestamps
        ):
            invalid.append(session_id)
            continue
        covered += 1
    timestamps = [
        _parse_utc(record["timestamp_utc"])
        for records in sessions.values()
        for record in records
    ]
    return SessionContextCoverage(
        stream,
        len(sessions),
        covered,
        len(excluded_sessions),
        tuple(sorted(excluded_sessions)),
        tuple(missing),
        tuple(sorted(invalid)),
        tuple(corrupt),
        min(timestamps) if timestamps else None,
        max(timestamps) if timestamps else None,
    )


def attach_session_context(
    events: list[MarketEvent] | tuple[MarketEvent, ...],
    context: HistoricalSessionContext,
) -> tuple[MarketEvent, ...]:
    """Attach manifest boundaries in memory without modifying the raw source."""
    enriched: list[MarketEvent] = []
    for event in events:
        if event.symbol_context and event.symbol_context != context.symbol:
            raise SessionContextManifestError(
                f"session {context.session_id} contains an unexpected symbol"
            )
        timestamp = event.timestamp_utc
        if timestamp.tzinfo is None:
            raise SessionContextManifestError("event timestamp must be timezone-aware")
        timestamp_utc = timestamp.astimezone(timezone.utc)
        if not context.normalized_open_utc <= timestamp_utc <= context.normalized_close_utc:
            raise SessionContextManifestError(
                f"event timestamp is outside context for session {context.session_id}"
            )
        enriched.append(
            replace(
                event,
                timestamp_utc=timestamp_utc,
                session_open_utc=context.normalized_open_utc,
                session_close_utc=context.normalized_close_utc,
            )
        )
    return tuple(enriched)


def _parse_utc(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be an ISO string")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return parsed.astimezone(timezone.utc)
