import json
from datetime import datetime, timezone

from sn1per.adapters.session_context import (
    NATIVE_SESSION_CONTEXT_SOURCE,
    FileSessionContextProvider,
)


def test_native_mql5_sidecar_resolves_identity_and_utc_bounds(tmp_path) -> None:
    path = tmp_path / "session-context.json"
    path.write_text(
        json.dumps(
            {
                "symbol": "WINV26",
                "session_id": "MT5:WINV26:2026-09-03:0",
                "session_open_utc": "2026-09-03T12:00:00Z",
                "session_close_utc": "2026-09-03T20:00:00Z",
                "source": NATIVE_SESSION_CONTEXT_SOURCE,
                "provenance": "server=TEST;server_offset_seconds=-10800;session_count=1",
                "quality_flags": ["valid"],
            }
        ),
        encoding="utf-8",
    )

    result = FileSessionContextProvider(path)(
        "WINV26", datetime(2026, 9, 3, 15, tzinfo=timezone.utc)
    )

    assert result is not None
    assert result.valid
    assert result.session_id == "MT5:WINV26:2026-09-03:0"
    assert result.session_open_utc == datetime(2026, 9, 3, 12, tzinfo=timezone.utc)


def test_native_mql5_sidecar_rejects_non_native_source(tmp_path) -> None:
    path = tmp_path / "session-context.json"
    path.write_text(
        json.dumps(
            {
                "session_id": "other",
                "session_open_utc": "2026-09-03T12:00:00Z",
                "session_close_utc": "2026-09-03T20:00:00Z",
                "source": "first_last_tick",
                "provenance": "derived",
                "quality_flags": [],
            }
        ),
        encoding="utf-8",
    )

    result = FileSessionContextProvider(path)(
        "WINV26", datetime(2026, 9, 3, 15, tzinfo=timezone.utc)
    )

    assert result is not None
    assert result.valid is False
    assert "invalid:session_context_file" in result.quality_flags


def test_native_mql5_sidecar_excludes_ticks_outside_current_window(tmp_path) -> None:
    path = tmp_path / "session-context.json"
    path.write_text(
        json.dumps(
            {
                "session_id": "MT5:WINV26:2026-09-03:0",
                "session_open_utc": "2026-09-03T12:00:00+00:00",
                "session_close_utc": "2026-09-03T20:00:00+00:00",
                "source": NATIVE_SESSION_CONTEXT_SOURCE,
                "provenance": "server=TEST;server_offset_seconds=0;session_count=1",
                "quality_flags": [],
            }
        ),
        encoding="utf-8",
    )

    result = FileSessionContextProvider(path)(
        "WINV26", datetime(2026, 9, 3, 21, tzinfo=timezone.utc)
    )

    assert result is None
