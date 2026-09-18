import json
from datetime import datetime, timedelta, timezone

from sn1per.adapters.mt5 import Mt5Tick
from sn1per.market.accumulation import accumulate_real, analyze_real_accumulation


class FakeAdapter:
    def __init__(self, ticks):
        self.ticks = ticks

    def stream_ticks(self, symbol, **kwargs):
        del symbol, kwargs
        yield from self.ticks


def _tick(timestamp, session_id="MT5:WINV26:20260903:0"):
    opened = datetime(2026, 9, 3, 3, tzinfo=timezone.utc)
    closed = opened + timedelta(hours=8)
    return Mt5Tick(
        "WINV26", timestamp, 130000, 130001, 130000.5, 10,
        session_open_utc=opened,
        session_close_utc=closed,
        session_id=session_id,
        session_source="MT5_MQL5_SYMBOL_INFO_SESSION_TRADE",
        session_provenance="server=TEST;server_offset_seconds=-10800;session_count=1",
    )


def test_accumulation_persists_native_identity_and_snapshots(tmp_path):
    result = accumulate_real(
        FakeAdapter([_tick(datetime(2026, 9, 3, 4, tzinfo=timezone.utc))]),
        symbol="WINV26",
        data_dir=tmp_path,
    )
    assert result["sessions_observed"] == 1
    metadata = json.loads(
        (tmp_path / "experience" / "session_metadata.jsonl").read_text().splitlines()[0]
    )
    assert metadata["native_session_id"] == "MT5:WINV26:20260903:0"
    assert metadata["complete"] is False
    assert (tmp_path / "experience" / "feature_snapshots.jsonl").exists()
    assert list((tmp_path / "raw" / "ticks").rglob("*.parquet"))


def test_accumulation_diagnostic_reports_real_counts_and_drift(tmp_path):
    accumulate_real(
        FakeAdapter([_tick(datetime(2026, 9, 3, 4, tzinfo=timezone.utc))]),
        symbol="WINV26",
        data_dir=tmp_path,
    )
    report = analyze_real_accumulation(tmp_path)
    assert report["sessions_observed"] == 1
    assert report["sessions_complete"] == 0
    assert report["context_coverage_percent"] == 0.0
    assert report["status"] == "ACCUMULATING"
    assert report["ready_for_intraday_context_v1_experiment"] is False
    assert report["metadata_drift"]["drift_detected"] is False
