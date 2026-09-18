import json
from datetime import datetime, timedelta, timezone

from sn1per.domain import MarketEvent
from sn1per.experience import ExperienceStore
from sn1per.experience.store import scan_metrics_count, scan_metrics_since
from sn1per.ml.lifecycle import real_retraining_due


def _events(count: int = 8) -> tuple[MarketEvent, ...]:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return tuple(
        MarketEvent(
            start + timedelta(seconds=index),
            bid=100 + index,
            ask=101 + index,
            last=100.5 + index,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(count)
    )


def test_real_experience_is_append_only_and_matures_both_sides(tmp_path) -> None:
    store = ExperienceStore(tmp_path, session_id="live-001", origin="REAL")
    events = _events()
    store.record_market_event(events[0])
    matured = store.mature(events, [0], target_points=3, stop_points=2)
    store.record_execution(
        {
            "status": "ACCEPTED",
            "model_id": "active-001",
            "symbol": "WING27",
            "side": "LONG",
            "quantity": 1,
        }
    )

    assert matured.label_count == 2
    assert {label.side.value for label in matured.labels} == {"LONG", "SHORT"}
    records = store.read_records("labels")
    assert len(records) == 2
    assert {record["origin"] for record in records} == {"REAL"}
    assert store.read_records("executions")[0]["model_id"] == "active-001"
    assert store.mature(events, [0], target_points=3, stop_points=2).label_count == 0


def test_unresolved_live_outcome_is_rechecked_when_later_ticks_arrive(tmp_path) -> None:
    store = ExperienceStore(tmp_path, session_id="live-002", origin="REAL")
    events = _events()
    for event in events[:2]:
        store.record_market_event(event)
    first = store.mature(events[:2], [0], target_points=3, stop_points=2)
    assert {label.outcome.value for label in first.labels} == {"SL", "UNRESOLVED"}

    for event in events[2:]:
        store.record_market_event(event)
    second = store.mature(events, [0], target_points=3, stop_points=2)
    assert {label.outcome.value for label in second.labels} == {"TP"}


def test_pending_real_label_becomes_finalized_after_future_evidence(tmp_path) -> None:
    store = ExperienceStore(tmp_path, session_id="live-003", origin="REAL")
    events = _events()
    for event in events[:2]:
        store.record_market_event(event)
    first = store.mature(events[:2], [0], target_points=3, stop_points=2)
    assert first.label_count == 2
    assert store.pending_real_count() == 1
    assert store.finalized_real_count() == 1

    store.record_execution({"status": "ACCEPTED", "side": "LONG", "quantity": 1})
    for event in events[2:]:
        store.record_market_event(event)
    second = store.mature(events, [0], target_points=3, stop_points=2)
    assert {label.outcome.value for label in second.labels} == {"TP"}
    assert store.pending_real_count() == 0
    assert store.finalized_real_count() == 2
    assert real_retraining_due(store.finalized_real_count(), 2)


def test_experience_origins_are_explicit(tmp_path) -> None:
    real = ExperienceStore(tmp_path, session_id="real", origin="REAL")
    synthetic = ExperienceStore(tmp_path, session_id="synthetic", origin="SYNTHETIC")
    real.record_market_event(_events()[0])
    synthetic.record_market_event(_events()[0])
    records = real.read_records("market_events") + synthetic.read_records("market_events")
    assert {record["origin"] for record in records} == {"REAL", "SYNTHETIC"}
    discovered = ExperienceStore.discover(tmp_path)
    assert {(item.session_id, item.origin) for item in discovered} == {
        ("real", "REAL"),
        ("synthetic", "SYNTHETIC"),
    }


def test_synthetic_maturation_cannot_satisfy_real_trigger(tmp_path) -> None:
    store = ExperienceStore(tmp_path, session_id="synthetic", origin="SYNTHETIC")
    store.mature(_events(), [0], target_points=3, stop_points=2)
    assert store.finalized_real_count() == 0
    assert not real_retraining_due(store.finalized_real_count(), 1)


def test_jsonl_reader_preserves_valid_records_and_skips_corrupt_history(tmp_path) -> None:
    path = tmp_path / "experience" / "market_events.jsonl"
    path.parent.mkdir()
    valid = {
        "session_id": "live-valid",
        "origin": "REAL",
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
    }
    path.write_text(json.dumps(valid) + "\n0}\n" + json.dumps(valid) + "\n", encoding="utf-8")

    store = ExperienceStore(tmp_path, session_id="live-valid", origin="REAL")
    assert len(store.read_records("market_events")) == 2
    assert [item.session_id for item in ExperienceStore.discover(tmp_path)] == ["live-valid"]


def test_jsonl_reader_recovers_concatenated_json_objects(tmp_path) -> None:
    path = tmp_path / "experience" / "market_events.jsonl"
    path.parent.mkdir()
    record = {"session_id": "live-valid", "origin": "REAL"}
    path.write_text(json.dumps(record) + json.dumps(record) + "\n", encoding="utf-8")

    store = ExperienceStore(tmp_path, session_id="live-valid", origin="REAL")
    assert len(store.read_records("market_events")) == 2


def test_live_store_does_not_restore_history_until_requested(tmp_path) -> None:
    path = tmp_path / "experience" / "labels.jsonl"
    path.parent.mkdir()
    path.write_text("not-json\n", encoding="utf-8")
    start = scan_metrics_count()

    ExperienceStore(tmp_path, session_id="live-new", origin="REAL", load_existing=False)

    assert scan_metrics_since(start) == ()


def test_live_maturation_uses_current_events_without_history_scans(tmp_path) -> None:
    store = ExperienceStore(
        tmp_path, session_id="live-incremental", origin="REAL", load_existing=False
    )
    events = _events()
    start = scan_metrics_count()

    store.mature(events[:2], [0], target_points=3, stop_points=2)
    store.mature(events, [0], target_points=3, stop_points=2)

    scans = scan_metrics_since(start)
    assert scans == ()
    assert store.pending_real_count() == 0
    assert store.finalized_real_count() == 2


def test_history_scan_metrics_and_cache_are_deterministic(tmp_path, caplog) -> None:
    path = tmp_path / "experience" / "market_events.jsonl"
    path.parent.mkdir()
    record = {"session_id": "live", "origin": "REAL"}
    path.write_text(json.dumps(record) + "\n0}\n", encoding="utf-8")
    start = scan_metrics_count()

    store = ExperienceStore(tmp_path, session_id="live", origin="REAL", load_existing=False)
    assert len(store.read_records("market_events")) == 1
    assert len(store.read_records("market_events")) == 1

    metrics = scan_metrics_since(start)
    assert len(metrics) == 1
    assert metrics[0]["file"] == str(path)
    assert metrics[0]["bytes"] == path.stat().st_size
    assert metrics[0]["records"] == 1
    assert metrics[0]["malformed_records"] == 1
    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len([record for record in warnings if record.name == "sn1per.experience"]) == 1


def test_streaming_labels_match_offline_across_batches_and_equal_timestamps(tmp_path) -> None:
    from dataclasses import replace

    from sn1per.labels.labeler import OfflineLabeler

    events = list(_events(80))
    # Two opposite barrier hits at the same timestamp must remain ambiguous.
    events[2] = replace(events[2], bid=110, ask=111, last=110)
    events[3] = replace(events[3], timestamp_utc=events[2].timestamp_utc,
                        bid=90, ask=91, last=90)
    expected = OfflineLabeler(3, 2, session_id="batch").label(events).labels
    for batch_size in (1, 3, 17, 80):
        store = ExperienceStore(tmp_path / str(batch_size), session_id="batch",
                                origin="REAL", load_existing=False)
        for start in range(0, len(events), batch_size):
            batch = events[start:start + batch_size]
            store.mature_batch(batch, range(len(batch)), target_points=3, stop_points=2,
                               final=start + batch_size >= len(events))
        actual = {(r["timestamp_utc"], r["side"], r["source_sequence"]): r
                  for r in store.read_records("labels")}
        for label in expected:
            row = actual[(label.timestamp_utc.isoformat(), label.side.value, label.source_sequence)]
            assert row["outcome"] == label.outcome.value
            assert row["outcome_timestamp_utc"] == (
                label.outcome_timestamp_utc.isoformat() if label.outcome_timestamp_utc else None
            )
        assert len(actual) == len(expected)
        assert store._label_outcomes == {}  # complete history is never retained in RAM
        assert not store._live_pending_candidates
        assert store.finalized_real_count() + store.pending_real_count() == len(expected)


def test_streaming_pending_survives_reopen_without_raw_history_scan(tmp_path) -> None:
    store = ExperienceStore(tmp_path, session_id="persisted", origin="REAL", load_existing=False)
    events = _events(8)
    store.mature_batch(events[:2], [0], target_points=3, stop_points=2)
    checkpoint = scan_metrics_count()
    reopened = ExperienceStore(tmp_path, session_id="persisted", origin="REAL", load_existing=False)
    reopened.mature_batch(events[2:], [], target_points=3, stop_points=2, final=True)
    assert reopened.finalized_real_count() == 2
    assert reopened.pending_real_count() == 0
    assert scan_metrics_since(checkpoint) == ()
