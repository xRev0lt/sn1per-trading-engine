"""Runtime session-context providers backed by explicit external state."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .mt5 import SessionContextResolution

NATIVE_SESSION_CONTEXT_SOURCE = "MT5_MQL5_SYMBOL_INFO_SESSION_TRADE"


class FileSessionContextProvider:
    """Read the current authoritative session from an externally managed JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._signature: tuple[int, int] | None = None
        self._resolution: SessionContextResolution | None = None

    def __call__(self, symbol: str, timestamp_utc: datetime) -> SessionContextResolution | None:
        try:
            stat = self.path.stat()
        except OSError:
            return None
        signature = (stat.st_mtime_ns, stat.st_size)
        if signature != self._signature:
            self._resolution = self._read()
            self._signature = signature
        resolution = self._resolution
        if resolution is None:
            return None
        if resolution.session_id is not None and resolution.session_id.strip() == "":
            return SessionContextResolution(
                None,
                None,
                None,
                resolution.source,
                resolution.provenance,
                frozenset({"invalid:session_context_identity"}),
            )
        if resolution.source == "unavailable":
            return resolution
        if resolution.session_open_utc is None or resolution.session_close_utc is None:
            return resolution
        if not resolution.session_open_utc <= timestamp_utc <= resolution.session_close_utc:
            return None
        return resolution

    def _read(self) -> SessionContextResolution:
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise ValueError("document must be an object")
            source = _required(document, "source")
            if source != NATIVE_SESSION_CONTEXT_SOURCE:
                raise ValueError("source is not the native MQL5 session provider")
            return SessionContextResolution(
                str(document["session_id"]),
                _utc(document["session_open_utc"]),
                _utc(document["session_close_utc"]),
                source,
                _required(document, "provenance"),
                _quality_flags(document.get("quality_flags")),
            )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return SessionContextResolution(
                None,
                None,
                None,
                "unavailable",
                "invalid_file",
                frozenset({"invalid:session_context_file"}),
            )


def _required(document: dict[str, Any], field: str) -> str:
    value = document.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _quality_flags(value: object) -> frozenset[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return frozenset({"invalid:session_context_quality"})
    return frozenset(item for item in value if item != "valid")


def _utc(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("session timestamps must be ISO or native MQL5 strings")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        # MQL5's native TimeToString format uses dotted dates and a space.
        native = value[:-1] if value.endswith("Z") else value
        parsed = datetime.strptime(native, "%Y.%m.%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        )
    if parsed.tzinfo is None:
        raise ValueError("session timestamps must be timezone-aware")
    return parsed.astimezone(timezone.utc)
