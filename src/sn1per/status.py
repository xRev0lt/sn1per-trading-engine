"""Atomic runtime status snapshots and the shared local heartbeat contract.

The runtime refreshes an ONLINE snapshot every two seconds. Consumers classify
heartbeat age above 10 seconds as STALE and above 30 seconds as OFFLINE.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from time import sleep
from typing import Any


class StatusBridgeError(ValueError):
    """Raised when a status snapshot cannot be written safely."""


class StatusBridgeOwnershipError(StatusBridgeError):
    """Raised when another live runtime currently owns the status bridge."""


HEARTBEAT_INTERVAL_SECONDS = 2.0
STALE_AFTER_SECONDS = 10.0
OFFLINE_AFTER_SECONDS = 30.0


def default_status_path(filename: str = "sn1per_status.json") -> Path:
    """Resolve the MT5 FILE_COMMON directory without depending on a terminal account."""
    app_data = os.environ.get("APPDATA")
    if not app_data:
        app_data = str(Path.home() / "AppData" / "Roaming")
    return Path(app_data) / "MetaQuotes" / "Terminal" / "Common" / "Files" / filename


class StatusBridge:
    """Write complete snapshots by replacing a same-directory temporary file."""

    def __init__(self, path: str | Path | None = None) -> None:
        requested = Path(path) if path is not None else Path("sn1per_status.json")
        self.path = requested if requested.is_absolute() else default_status_path(str(requested))
        self.lock_path = self.path.with_name(f".{self.path.name}.lock")
        self._owns_bridge = False
        self._publication_lock = RLock()

    def acquire(self) -> None:
        """Atomically acquire ownership, reclaiming only stale/dead owners."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                descriptor = os.open(
                    self.lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
            except FileExistsError:
                # Ownership begins at exclusive lock creation, before the first heartbeat.
                try:
                    lock_pid = int(self.lock_path.read_text(encoding="ascii").strip())
                except (OSError, ValueError):
                    lock_pid = None
                if lock_pid is not None and _pid_is_alive(lock_pid):
                    raise StatusBridgeOwnershipError(
                        f"status bridge is owned by live runtime PID {lock_pid}"
                    )
                if lock_pid is None:
                    try:
                        age = (
                            datetime.now(timezone.utc).timestamp() - self.lock_path.stat().st_mtime
                        )
                    except FileNotFoundError:
                        continue
                    if age < 10:
                        raise StatusBridgeOwnershipError("status bridge owner is starting")
                current = self._read_payload()
                if _snapshot_owner_is_fresh(current):
                    owner = current.get("runtime_pid")
                    raise StatusBridgeOwnershipError(
                        f"status bridge is owned by live runtime PID {owner}"
                    )
                try:
                    self.lock_path.unlink()
                except FileNotFoundError:
                    continue
                continue
            else:
                try:
                    os.write(descriptor, str(os.getpid()).encode("ascii"))
                finally:
                    os.close(descriptor)
                self._owns_bridge = True
                current = self._read_payload()
                if _snapshot_owner_is_fresh(current) and current.get("runtime_pid") != os.getpid():
                    self.release()
                    owner = current.get("runtime_pid")
                    raise StatusBridgeOwnershipError(
                        f"status bridge is owned by live runtime PID {owner}"
                    )
                return
        raise StatusBridgeOwnershipError("status bridge ownership changed during acquisition")

    def release(self) -> None:
        """Release the ownership marker; crash recovery handles abandoned markers."""
        if not self._owns_bridge:
            return
        self._owns_bridge = False
        try:
            lock_owner = self.lock_path.read_text(encoding="ascii").strip()
            if lock_owner == str(os.getpid()):
                self.lock_path.unlink()
        except (FileNotFoundError, OSError):
            return

    def write(self, payload: dict[str, Any]) -> Path:
        with self._publication_lock:
            return self._write(payload)

    def _write(self, payload: dict[str, Any]) -> Path:
        required = {"runtime_status", "heartbeat_utc", "heartbeat_epoch"}
        if not required.issubset(payload):
            raise StatusBridgeError("status snapshot is missing required heartbeat fields")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        current = self._read_payload()
        current_age = OFFLINE_AFTER_SECONDS + 1
        if isinstance(current, dict):
            try:
                raw_heartbeat = current.get("heartbeat_epoch")
                if raw_heartbeat is None:
                    raw_heartbeat = current["heartbeat_epoch_utc"]
                current_age = datetime.now(timezone.utc).timestamp() - float(raw_heartbeat)
            except (KeyError, TypeError, ValueError):
                pass
        if payload.get("runtime_status") == "ONLINE" and isinstance(current, dict):
            current_pid = current.get("runtime_pid")
            if (
                current.get("runtime_status") == "ONLINE"
                and current_pid not in (None, os.getpid())
                and 0 <= current_age <= OFFLINE_AFTER_SECONDS
            ):
                return self.path
        if (
            payload.get("runtime_status") == "OFFLINE"
            and isinstance(current, dict)
            and current.get("runtime_status") == "ONLINE"
            and current.get("runtime_pid") not in (None, os.getpid())
            and 0 <= current_age <= OFFLINE_AFTER_SECONDS
        ):
            return self.path
        payload = dict(payload)
        if payload.get("runtime_status") == "ONLINE":
            payload["runtime_pid"] = os.getpid()
        else:
            payload.setdefault("runtime_pid", os.getpid())
        payload["status_path"] = str(self.path.resolve())
        encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                handle.write(encoded + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                temporary = Path(handle.name)
            for attempt in range(4):
                try:
                    os.replace(temporary, self.path)
                    break
                except PermissionError:
                    if attempt == 3:
                        raise
                    sleep(0.005 * (attempt + 1))
        except OSError as exc:
            raise StatusBridgeError(f"could not write status snapshot: {self.path}") from exc
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return self.path

    def refresh_heartbeat(self) -> bool:
        """Refresh only a live snapshot, preserving all existing telemetry."""
        with self._publication_lock:
            return self._refresh_heartbeat()

    def _refresh_heartbeat(self) -> bool:
        payload = self._read_payload()
        if payload is None:
            return False
        if payload.get("runtime_status") != "ONLINE" or payload.get("runtime_pid") not in (
            None,
            os.getpid(),
        ):
            return False
        payload.update(_heartbeat_fields())
        self.write(payload)
        return True

    def mark_offline(self) -> Path:
        """Publish OFFLINE while retaining the last useful snapshot fields."""
        payload = self._read_payload()
        if payload is None:
            payload = heartbeat_payload(runtime_status="OFFLINE")
        if not isinstance(payload, dict):
            payload = heartbeat_payload(runtime_status="OFFLINE")
        payload.update(_heartbeat_fields())
        payload["runtime_status"] = "OFFLINE"
        return self.write(payload)

    def _read_payload(self) -> dict[str, Any] | None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None


def heartbeat_payload(**fields: Any) -> dict[str, Any]:
    return {
        "status_schema_version": "status-v1",
        "runtime_status": "ONLINE",
        **_heartbeat_fields(),
        **fields,
    }


def _snapshot_owner_is_fresh(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict) or payload.get("runtime_status") != "ONLINE":
        return False
    owner = payload.get("runtime_pid")
    try:
        owner_pid = int(owner)
        raw_heartbeat = payload.get("heartbeat_epoch", payload.get("heartbeat_epoch_utc"))
        age = datetime.now(timezone.utc).timestamp() - float(raw_heartbeat)
    except (TypeError, ValueError):
        return False
    return owner_pid > 0 and _pid_is_alive(owner_pid) and 0 <= age <= OFFLINE_AFTER_SECONDS


def _pid_is_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.GetExitCodeProcess.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if handle:
                exit_code = ctypes.c_uint32(0)
                is_active = bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)))
                kernel32.CloseHandle(handle)
                return is_active and exit_code.value == 259
            return ctypes.get_last_error() == 5
        except (AttributeError, OSError):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _heartbeat_fields() -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "heartbeat_utc": now.isoformat(),
        "heartbeat_epoch": now.timestamp(),
        # Retain the explicit UTC name for existing consumers and fixtures.
        "heartbeat_epoch_utc": now.timestamp(),
        "heartbeat_interval_seconds": HEARTBEAT_INTERVAL_SECONDS,
        "stale_after_seconds": STALE_AFTER_SECONDS,
        "offline_after_seconds": OFFLINE_AFTER_SECONDS,
    }


def liveness_state(payload: Any, *, now_epoch: float | None = None) -> str:
    """Evaluate the documented status contract independently of runtime cooperation."""
    if not isinstance(payload, dict) or payload.get("status_schema_version") != "status-v1":
        return "OFFLINE"
    if payload.get("runtime_status") != "ONLINE":
        return "OFFLINE"
    try:
        raw_heartbeat = payload.get("heartbeat_epoch", payload.get("heartbeat_epoch_utc"))
        heartbeat = float(raw_heartbeat)
    except (KeyError, TypeError, ValueError):
        return "OFFLINE"
    if not math.isfinite(heartbeat) or heartbeat <= 0:
        return "OFFLINE"
    current = datetime.now(timezone.utc).timestamp() if now_epoch is None else float(now_epoch)
    age = current - heartbeat
    if age < -STALE_AFTER_SECONDS:
        return "OFFLINE"
    if age > OFFLINE_AFTER_SECONDS:
        return "OFFLINE"
    if age > STALE_AFTER_SECONDS:
        return "STALE"
    return "ONLINE"
