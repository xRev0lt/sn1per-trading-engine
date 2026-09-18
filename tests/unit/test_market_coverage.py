from datetime import datetime, timedelta, timezone

from sn1per.domain import MarketEvent
from sn1per.market.coverage import analyze_coverage
from sn1per.market.recorder import TickRecorder


def _events(count: int, start: datetime) -> list[MarketEvent]:
    return [
        MarketEvent(
            timestamp_utc=start + timedelta(seconds=index),
            bid=100.0 + index,
            ask=101.0 + index,
            last=100.5 + index,
            volume=10.0,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(count)
    ]


def test_coverage_aggregates_recorded_sessions_and_is_deterministic(tmp_path) -> None:
    recorder = TickRecorder(tmp_path)
    start = datetime(2026, 8, 31, 12, tzinfo=timezone.utc)
    recorder.record(_events(160, start), symbol="WING27", session_id="session-long")
    recorder.record(
        _events(3, start + timedelta(hours=1)), symbol="WING27", session_id="session-short"
    )

    first = analyze_coverage(tmp_path)
    second = analyze_coverage(tmp_path)

    assert first == second
    assert first["schema_version"] == "coverage-v0"
    assert first["unique_sessions"] == 2
    assert first["session_files"] == 2
    assert first["symbols"] == ["WING27"]
    assert first["total_ticks"] == 163
    assert first["temporal_train_validation_test_possible"] is False
    long_session = first["sessions"][0]
    assert long_session["feature_ready_snapshot_count"] > 0
    assert long_session["label_counts"]["LONG"]["TP"] > 0
    assert long_session["supervised_examples"]["total"] > 0
    assert long_session["integrity_issues"] == []


def test_coverage_reports_raw_integrity_issues_without_processing_invalid_session(tmp_path) -> None:
    recorder = TickRecorder(tmp_path)
    start = datetime(2026, 8, 31, 12, tzinfo=timezone.utc)
    metadata = recorder.record(_events(3, start), symbol="WING27", session_id="valid")
    bad_path = metadata.path.with_name("bad.parquet")
    import polars as pl

    frame = pl.read_parquet(metadata.path)
    frame.with_columns(pl.Series("source_sequence", [0, 0, 2])).write_parquet(bad_path)

    report = analyze_coverage(tmp_path)
    bad = next(session for session in report["sessions"] if session["session_id"] == "bad")
    assert bad["chronological_integrity"] is False
    assert bad["duplicate_source_sequence_count"] == 1
    assert bad["source_sequence_issue_count"] == 1
    assert "duplicate_source_sequences" in bad["integrity_issues"]
    assert bad["supervised_examples"]["total"] == 0
