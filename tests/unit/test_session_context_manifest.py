import json
from datetime import datetime, timezone

import pytest

from sn1per.market.session_context import (
    SESSION_CONTEXT_SCHEMA_VERSION,
    SessionContextManifestError,
    attach_session_context,
    audit_session_context_coverage,
    load_session_context_manifest,
)


def _manifest(path, session_id="real-1"):
    path.write_text(
        json.dumps(
            {
                "schema_version": SESSION_CONTEXT_SCHEMA_VERSION,
                "source": "exchange-export",
                "provenance": "https://official.example/session/2026-09-01",
                "sessions": [
                    {
                        "session_id": session_id,
                        "symbol": "WINV26",
                        "session_open_utc": "2026-09-01T09:00:00+00:00",
                        "session_close_utc": "2026-09-01T18:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_manifest_requires_explicit_provenance(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    _manifest(path)
    contexts = load_session_context_manifest(path)
    assert contexts["real-1"].normalized_open_utc == datetime(
        2026, 9, 1, 9, tzinfo=timezone.utc
    )

    path.write_text(
        json.dumps(
            {
                "schema_version": SESSION_CONTEXT_SCHEMA_VERSION,
                "sessions": [
                    {
                        "session_id": "real-1",
                        "symbol": "WINV26",
                        "session_open_utc": "2026-09-01T09:00:00+00:00",
                        "session_close_utc": "2026-09-01T18:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SessionContextManifestError):
        load_session_context_manifest(path)


def test_coverage_reports_missing_context_exclusions_and_corruption(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    _manifest(manifest)
    stream = tmp_path / "market_events.jsonl"
    rows = [
        {"origin": "REAL", "session_id": "real-1", "symbol": "WINV26",
         "timestamp_utc": "2026-09-01T10:00:00+00:00"},
        {"origin": "REAL", "session_id": "jan-fixture", "symbol": "WINV26",
         "timestamp_utc": "2026-01-01T10:00:00+00:00"},
        {"origin": "REAL", "session_id": "real-2", "symbol": "WINV26",
         "timestamp_utc": "2026-09-01T10:00:00+00:00"},
    ]
    stream.write_text("\n".join(json.dumps(row) for row in rows) + "\nnot-json\n", encoding="utf-8")

    report = audit_session_context_coverage(
        stream, manifest, excluded_dates=frozenset({"2026-01-01"})
    )

    assert report.real_sessions_found == 2
    assert report.sessions_with_valid_context == 1
    assert report.missing_context_session_ids == ("real-2",)
    assert report.excluded_session_ids == ("jan-fixture",)
    assert len(report.corrupt_lines) == 1
    assert report.ready is False


def test_manifest_context_enriches_events_without_changing_source_identity(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    _manifest(manifest)
    context = load_session_context_manifest(manifest)["real-1"]
    from sn1per.domain import MarketEvent

    event = MarketEvent(
        datetime(2026, 9, 1, 10, tzinfo=timezone.utc),
        99.0,
        101.0,
        100.0,
        1.0,
        source_sequence=4,
        symbol_context="WINV26",
    )
    enriched = attach_session_context((event,), context)[0]
    assert enriched.source_sequence == event.source_sequence
    assert enriched.session_open_utc == context.normalized_open_utc
    assert event.session_open_utc is None

    with pytest.raises(SessionContextManifestError):
        attach_session_context(
            (event.__class__(datetime(2026, 9, 1, 8, tzinfo=timezone.utc), 99, 101, 100, 1),),
            context,
        )
