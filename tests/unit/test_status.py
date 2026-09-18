import json

import pytest

from sn1per.status import (
    StatusBridge,
    StatusBridgeOwnershipError,
    heartbeat_payload,
    liveness_state,
)


def test_heartbeat_read_modify_write_cannot_overwrite_newer_fields(tmp_path, monkeypatch):
    from threading import Event, Thread, current_thread

    bridge = StatusBridge(tmp_path / "concurrent.json")
    bridge.write(heartbeat_payload(sequence=1))
    read, release = Event(), Event()
    original = bridge._read_payload

    def paused_read():
        payload = original()
        if current_thread().name == "test-heartbeat" and not read.is_set():
            read.set()
            assert release.wait(5)
        return payload

    monkeypatch.setattr(bridge, "_read_payload", paused_read)
    heartbeat = Thread(target=bridge.refresh_heartbeat, name="test-heartbeat")
    heartbeat.start()
    assert read.wait(5)
    writer = Thread(target=lambda: bridge.write(heartbeat_payload(sequence=2)))
    writer.start()
    release.set()
    heartbeat.join(5)
    writer.join(5)
    assert json.loads(bridge.path.read_text())["sequence"] == 2


def test_status_retries_transient_windows_reader_lock(tmp_path, monkeypatch):
    import sn1per.status as module

    original = module.os.replace
    attempts = []

    def replace(source, target):
        attempts.append(target)
        if len(attempts) < 3:
            raise PermissionError("reader holds file")
        original(source, target)

    monkeypatch.setattr(module.os, "replace", replace)
    bridge = StatusBridge(tmp_path / "retry.json")
    bridge.write(heartbeat_payload(sequence=3))
    assert len(attempts) == 3
    assert json.loads(bridge.path.read_text())["sequence"] == 3


def test_status_snapshot_is_complete_and_atomically_replaced(tmp_path) -> None:
    path = tmp_path / "status.json"
    bridge = StatusBridge(path)
    bridge.write(heartbeat_payload(symbol="WING27", active_model_id="model-1"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["status_schema_version"] == "status-v1"
    assert payload["runtime_status"] == "ONLINE"
    assert payload["symbol"] == "WING27"
    assert payload["active_model_id"] == "model-1"
    assert payload["runtime_pid"] > 0
    assert payload["status_path"] == str(path.resolve())
    assert payload["heartbeat_epoch"] == payload["heartbeat_epoch_utc"]
    assert not tuple(tmp_path.glob("*.tmp"))


def test_heartbeat_refresh_preserves_telemetry_and_does_not_resurrect_offline(tmp_path) -> None:
    path = tmp_path / "status.json"
    bridge = StatusBridge(path)
    bridge.write(heartbeat_payload(symbol="WINV26", p_long=0.71, current_decision="LONG"))
    assert bridge.refresh_heartbeat() is True
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["symbol"] == "WINV26"
    assert payload["p_long"] == 0.71
    payload["runtime_status"] = "OFFLINE"
    bridge.write(payload)
    assert bridge.refresh_heartbeat() is False
    assert json.loads(path.read_text(encoding="utf-8"))["runtime_status"] == "OFFLINE"


def test_mark_offline_preserves_last_snapshot_fields(tmp_path) -> None:
    path = tmp_path / "status.json"
    bridge = StatusBridge(path)
    bridge.write(heartbeat_payload(symbol="WINV26", p_long=0.71))
    bridge.mark_offline()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["runtime_status"] == "OFFLINE"
    assert payload["symbol"] == "WINV26"
    assert payload["p_long"] == 0.71


def test_stale_runtime_cannot_publish_offline_over_a_newer_owner(tmp_path, monkeypatch) -> None:
    path = tmp_path / "status.json"
    bridge = StatusBridge(path)
    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 1001)
    bridge.write(heartbeat_payload(active_model_id="new-owner"))
    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 2002)
    assert bridge.mark_offline() == path
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["runtime_status"] == "ONLINE"
    assert payload["runtime_pid"] == 1001
    assert bridge.refresh_heartbeat() is False


def test_dead_stale_owner_is_reclaimed_and_released(tmp_path, monkeypatch) -> None:
    path = tmp_path / "status.json"
    stale = heartbeat_payload(runtime_status="ONLINE", active_model_id="old")
    stale["runtime_pid"] = 21788
    stale["heartbeat_epoch"] -= 242
    stale["heartbeat_epoch_utc"] = stale["heartbeat_epoch"]
    path.write_text(json.dumps(stale), encoding="utf-8")
    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 3003)
    monkeypatch.setattr("sn1per.status._pid_is_alive", lambda _pid: False)

    bridge = StatusBridge(path)
    bridge.acquire()
    bridge.write(heartbeat_payload(active_model_id="new"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["runtime_pid"] == 3003
    assert payload["runtime_status"] == "ONLINE"
    bridge.mark_offline()
    bridge.release()
    assert not bridge.lock_path.exists()


def test_fresh_live_owner_rejects_second_runtime(tmp_path, monkeypatch) -> None:
    path = tmp_path / "status.json"
    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 4004)
    owner = StatusBridge(path)
    owner.acquire()
    owner.write(heartbeat_payload(active_model_id="owner"))

    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 5005)
    monkeypatch.setattr("sn1per.status._pid_is_alive", lambda _pid: True)
    contender = StatusBridge(path)
    try:
        with pytest.raises(StatusBridgeOwnershipError, match="4004"):
            contender.acquire()
    finally:
        monkeypatch.setattr("sn1per.status.os.getpid", lambda: 4004)
        owner.mark_offline()
        owner.release()


def test_fresh_snapshot_without_lock_rejects_second_runtime(tmp_path, monkeypatch) -> None:
    path = tmp_path / "status.json"
    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 6006)
    owner = StatusBridge(path)
    owner.write(heartbeat_payload(active_model_id="owner"))
    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 7007)
    monkeypatch.setattr("sn1per.status._pid_is_alive", lambda _pid: True)

    with pytest.raises(StatusBridgeOwnershipError, match="6006"):
        StatusBridge(path).acquire()


def test_liveness_contract_covers_fresh_stale_offline_missing_and_malformed() -> None:
    payload = heartbeat_payload()
    heartbeat = payload["heartbeat_epoch"]
    assert liveness_state(payload, now_epoch=heartbeat + 5) == "ONLINE"
    assert liveness_state(payload, now_epoch=heartbeat + 15) == "STALE"
    assert liveness_state(payload, now_epoch=heartbeat + 31) == "OFFLINE"
    assert liveness_state(
        dict(payload, heartbeat_utc="not-an-iso-timestamp"), now_epoch=heartbeat + 5
    ) == "ONLINE"
    assert liveness_state({}, now_epoch=heartbeat) == "OFFLINE"
    malformed = dict(payload, status_schema_version="broken")
    assert liveness_state(malformed, now_epoch=heartbeat) == "OFFLINE"
    assert (
        liveness_state(dict(payload, heartbeat_epoch="not-a-number"), now_epoch=heartbeat)
        == "OFFLINE"
    )


def test_duplicate_runtime_rejected_before_first_heartbeat(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("sn1per.status.os.getpid", lambda: 1001)
    monkeypatch.setattr("sn1per.status._pid_is_alive", lambda pid: pid == 1001)
    owner = StatusBridge(tmp_path / "status.json")
    owner.acquire()
    try:
        monkeypatch.setattr("sn1per.status.os.getpid", lambda: 1002)
        with pytest.raises(StatusBridgeOwnershipError):
            StatusBridge(owner.path).acquire()
    finally:
        monkeypatch.setattr("sn1per.status.os.getpid", lambda: 1001)
        owner.release()
