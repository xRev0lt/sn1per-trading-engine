import threading

import pytest

from sn1per.experience import ExperienceStore
from sn1per.live.background import BackgroundFailure, BackgroundLane


def test_preserved_queue_blocks_only_at_capacity_and_drains_in_order():
    started, release, submitted = threading.Event(), threading.Event(), threading.Event()
    values = []
    lane = BackgroundLane("test-evidence", capacity=1)

    def first():
        started.set()
        assert release.wait(5)
        values.append(1)

    lane.submit(first)
    assert started.wait(5)
    lane.submit(values.append, 2)

    def third():
        lane.submit(values.append, 3)
        submitted.set()

    producer = threading.Thread(target=third)
    producer.start()
    assert not submitted.wait(0.03)
    release.set()
    producer.join(5)
    lane.close()
    assert submitted.is_set()
    assert values == [1, 2, 3]
    assert lane.high_water == 1
    assert lane.backpressure_ns > 0


def test_only_pending_optional_work_is_superseded():
    started, release = threading.Event(), threading.Event()
    values = []
    lane = BackgroundLane("test-explanation", coalesce=True)

    def first():
        started.set()
        assert release.wait(5)
        values.append(1)

    lane.submit(first)
    assert started.wait(5)
    lane.submit(values.append, 2)
    lane.submit(values.append, 3)
    release.set()
    lane.close()
    assert values == [1, 3]
    assert lane.superseded == 1
    assert lane.high_water == 1


def test_evidence_failure_is_explicit_and_prevents_new_work():
    lane = BackgroundLane("test-failed-evidence")

    def fail():
        raise OSError("disk unavailable")

    lane.submit(fail)
    with pytest.raises(BackgroundFailure, match="not confirmed durable"):
        lane.flush()
    with pytest.raises(BackgroundFailure):
        lane.submit(lambda: None)
    with pytest.raises(BackgroundFailure):
        lane.close()


def test_batched_evidence_is_durable_and_keeps_synchronous_default(tmp_path, monkeypatch):
    import sn1per.experience.store as module

    store = ExperienceStore(tmp_path, session_id="batch", origin="SYNTHETIC")
    fsyncs = []
    original = module.os.fsync

    def fsync(fd):
        fsyncs.append(fd)
        original(fd)

    monkeypatch.setattr(module.os, "fsync", fsync)
    with store.durable_batch():
        for index in range(10):
            store.record_lifecycle({"index": index})
        assert not fsyncs
    assert len(fsyncs) == 1
    assert [row["index"] for row in store.read_records("lifecycle")] == list(range(10))
    store.record_lifecycle({"index": 10})
    assert len(fsyncs) == 2


def test_large_single_task_keeps_durable_buffers_bounded(tmp_path):
    store = ExperienceStore(tmp_path, session_id="large-batch", origin="SYNTHETIC")
    with store.durable_batch():
        for index in range(3000):
            store.record_lifecycle({"index": index, "reason": "x" * 1000})
            assert store._append_local.buffer_bytes < 1024 * 1024
    assert [row["index"] for row in store.read_records("lifecycle")] == list(range(3000))


def test_optional_cadence_coalesces_waiting_work_without_delaying_producer():
    values = []
    lane = BackgroundLane("test-cadence", coalesce=True, min_interval_seconds=.1)
    lane.submit(values.append, 0)
    lane.flush()
    for index in range(1, 1001):
        lane.submit(values.append, index)
    lane.close()
    assert values[0] == 0 and values[-1] == 1000
    assert len(values) < 1001
    assert lane.completed + lane.superseded == lane.submitted == 1001
    assert lane.high_water == 1
