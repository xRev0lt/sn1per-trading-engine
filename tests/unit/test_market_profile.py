from datetime import datetime, timedelta, timezone

from sn1per.domain import MarketEvent
from sn1per.labels import process_recorded_session_labels
from sn1per.market.profile import profile_recorded_sessions, profile_session
from sn1per.market.recorder import TickRecorder


def test_profile_reuses_causal_features_and_matches_label_outcomes(tmp_path) -> None:
    start = datetime(2026, 8, 31, 12, tzinfo=timezone.utc)
    events = [
        MarketEvent(
            timestamp_utc=start + timedelta(seconds=index),
            bid=100 + index,
            ask=101 + index,
            last=100.5 + index,
            volume=10,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(160)
    ]
    path = TickRecorder(tmp_path).record(events, symbol="WING27", session_id="profile").path

    profile = profile_session(path)
    labeled = process_recorded_session_labels(path)
    expected = {
        side: {outcome: 0 for outcome in ("TP", "SL", "UNRESOLVED", "AMBIGUOUS")}
        for side in ("LONG", "SHORT")
    }
    for label in labeled.labels.labels:
        expected[label.side.value][label.outcome.value] += 1

    assert profile["feature_ready_snapshot_count"] > 0
    assert profile["label_counts"] == expected
    assert profile["supervised_examples"]["total"] > 0
    assert "robust_return_autocorrelation_lag1" in profile["price_dynamics"]
    assert "robust_volatility_clustering_abs_return_lag1" in profile["price_dynamics"]


def test_profile_deduplicates_overlapping_sessions_for_independent_experience(tmp_path) -> None:
    start = datetime(2026, 8, 31, 12, tzinfo=timezone.utc)
    events = [
        MarketEvent(
            timestamp_utc=start + timedelta(seconds=index),
            bid=100 + index,
            ask=101 + index,
            last=100.5 + index,
            volume=10,
            source_sequence=index,
            symbol_context=symbol,
        )
        for symbol in ("WINV26", "WIN$")
        for index in range(60)
    ]
    recorder = TickRecorder(tmp_path)
    recorder.record(events[:60], symbol="WINV26", session_id="dated")
    recorder.record(events[60:], symbol="WIN$", session_id="alias")

    profile = profile_recorded_sessions(tmp_path)

    assert profile["stored_session_count"] == 2
    assert profile["independent_session_count"] == 1
    assert profile["overlap_groups"][0]["member_count"] == 2
