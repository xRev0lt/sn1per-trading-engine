import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn1per.adapters.mt5 import Mt5Tick
from sn1per.domain import Prediction
from sn1per.features import FEATURE_NAMES
from sn1per.live import LiveModelResolutionError
from sn1per.runtime import run_operational
from sn1per.telemetry import TelemetryLiveness, read_model_live

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_evidence_failure_stops_runtime_and_releases_all_owned_workers(tmp_path, monkeypatch):
    from sn1per.experience import ExperienceStore
    from sn1per.live.background import BackgroundFailure

    calls = []
    source = SimpleNamespace(
        predictor=_Predictor(),
        path=tmp_path / "active",
        refresh=lambda: None,
        last_refresh_error=None,
    )

    def fail(*args, **kwargs):
        raise OSError("injected evidence disk failure")

    monkeypatch.setattr(ExperienceStore, "record_market_event", fail)
    with pytest.raises(BackgroundFailure, match="not confirmed durable"):
        run_operational(
            _config_for(tmp_path),
            model_root=tmp_path / "models",
            max_ticks=55,
            poll_interval=0,
            adapter_factory=lambda: _Adapter(calls),
            model_resolver=lambda *a, **kw: source,
            learning_starter=lambda *a, **kw: None,
            status_path=tmp_path / "status.json",
        )
    assert calls[-1] == "close"
    assert not (tmp_path / ".status.json.lock").exists()
    payload = json.loads((tmp_path / "status.json").read_text())
    assert payload["runtime_status"] == "OFFLINE"
    assert payload["recorder_state"] == "PERSISTENCE_FAILED"
    assert not any(
        t.name in {"sn1per-evidence", "sn1per-explanations", "sn1per-status"}
        for t in threading.enumerate()
    )


def _config_for(tmp_path: Path) -> Path:
    config_path = tmp_path / "sn1per.yaml"
    config_path.write_text(
        f"storage:\n  data_dir: '{tmp_path / 'data'}'\n",
        encoding="utf-8",
    )
    return config_path


class _Predictor:
    model_id = "active-001"
    feature_names = FEATURE_NAMES

    def predict(self, snapshot):
        return Prediction(snapshot.timestamp_utc, 0.5, 0.5, self.model_id, "features-v0")


class _Adapter:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.order_calls = 0

    def connect(self):
        self.calls.append("connect")
        return SimpleNamespace(connected=True)

    def discover_instruments(self, root):
        self.calls.append("discover")
        return (SimpleNamespace(name="WING27", trade_allowed=True),)

    def read_tick(self, symbol):
        self.calls.append("read_tick")
        return Mt5Tick(symbol, START, 100, 101, 100.5, 1)

    def read_positions(self, magic=0):
        self.calls.append("read_positions")
        return ()

    def stream_ticks(self, symbol, **kwargs):
        self.calls.append("stream")
        for index in range(kwargs["max_ticks"]):
            yield Mt5Tick(
                symbol,
                START + timedelta(seconds=index),
                100 + index,
                101 + index,
                100.5 + index,
                1,
            )

    def close(self):
        self.calls.append("close")


def test_run_initializes_in_safe_order_and_continues_when_learning_fails(tmp_path: Path) -> None:
    calls: list[str] = []
    adapter = _Adapter(calls)
    source = SimpleNamespace(
        predictor=_Predictor(),
        path=tmp_path / "active",
        refresh=lambda: None,
        last_refresh_error=None,
    )

    def failed_learning(*args, **kwargs):
        calls.append("learning")
        raise RuntimeError("learner unavailable")

    result = run_operational(
        _config_for(tmp_path),
        model_root=tmp_path / "models",
        max_ticks=55,
        poll_interval=0,
        adapter_factory=lambda: adapter,
        model_resolver=lambda *args, **kwargs: source,
        learning_starter=failed_learning,
        status_path=tmp_path / "status.json",
    )
    assert calls.index("connect") < calls.index("read_positions") < calls.index("learning")
    assert calls.index("stream") < calls.index("learning") < calls.index("close")
    assert result.events_observed == 55
    assert result.persisted_opportunities == result.predictions
    assert result.learning_status == "FAILED"
    assert result.learning_error == "learning startup failed: learner unavailable"
    status = __import__("json").loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["runtime_status"] == "OFFLINE"
    assert status["heartbeat_epoch_utc"] > 0
    assert status["active_model_id"] == "active-001"
    assert status["startup_timings"]["heartbeat_seconds"] is not None
    assert status["startup_timings"]["mt5_connected_seconds"] is not None
    assert status["startup_timings"]["first_event_seconds"] is not None
    assert status["startup_timings"]["first_prediction_seconds"] is not None
    model_live = read_model_live(tmp_path / "data" / "model_live.json")
    assert model_live.runtime_status is TelemetryLiveness.OFFLINE
    assert model_live.current_snapshot is not None
    assert len(model_live.recent_history) == result.predictions


def test_runtime_publishes_explicit_learning_archive_outcome(tmp_path: Path) -> None:
    calls: list[str] = []
    adapter = _Adapter(calls)
    source = SimpleNamespace(
        predictor=_Predictor(),
        path=tmp_path / "active",
        refresh=lambda: None,
        last_refresh_error=None,
    )

    class _CompletedLearning:
        def is_alive(self) -> bool:
            return False

        def result(self, timeout=None):
            del timeout
            return SimpleNamespace(
                report={
                    "promotion": {
                        "action": "ARCHIVE",
                        "candidate_id": "candidate-archive",
                        "candidate_score": -0.08,
                        "active_score": -0.02,
                        "net_improvement": -0.06,
                        "reason": "insufficient_net_improvement",
                        "predecessor_active_id": "active-001",
                        "completed_at_utc": "2026-09-02T20:00:00+00:00",
                    }
                }
            )

        def shutdown(self, timeout=0.25) -> None:
            del timeout

    result = run_operational(
        _config_for(tmp_path),
        model_root=tmp_path / "models",
        max_ticks=55,
        poll_interval=0,
        adapter_factory=lambda: adapter,
        model_resolver=lambda *args, **kwargs: source,
        learning_starter=lambda *args, **kwargs: _CompletedLearning(),
        status_path=tmp_path / "status.json",
    )

    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    finalization = status["learning"]["finalization"]
    assert result.learning_status == "COMPLETED_ARCHIVED"
    assert status["learning"]["state"] == "COMPLETED_ARCHIVED"
    assert finalization["candidate_id"] == "candidate-archive"
    assert finalization["evaluation_score"] == -0.08
    assert finalization["active_model_before"] == "active-001"
    assert finalization["active_model_after"] == "active-001"
    assert finalization["decision"] == "ARCHIVED"
    assert finalization["reason"] == "insufficient_net_improvement"
    assert finalization["completed_at"] == "2026-09-02T20:00:00+00:00"
    assert status["learning"]["decision"] == "ARCHIVED"
    assert status["learning"]["last_promotion_archive_result"]["event"] == "ARCHIVED"


def test_run_missing_active_fails_before_market_access(tmp_path: Path) -> None:
    connected = False

    def adapter_factory():
        nonlocal connected
        connected = True
        return _Adapter([])

    with pytest.raises(LiveModelResolutionError, match="no ACTIVE model exists"):
        run_operational(
            _config_for(tmp_path),
            model_root=tmp_path / "models",
            adapter_factory=adapter_factory,
            status_path=tmp_path / "status.json",
        )
    assert connected


def test_run_shutdown_leaves_existing_positions_and_places_no_order(tmp_path: Path) -> None:
    calls: list[str] = []
    adapter = _Adapter(calls)
    adapter.read_positions = lambda magic=0: (SimpleNamespace(symbol="WING27"),)
    source = SimpleNamespace(
        predictor=_Predictor(),
        path=tmp_path / "active",
        refresh=lambda: None,
        last_refresh_error=None,
    )
    result = run_operational(
        _config_for(tmp_path),
        model_root=tmp_path / "models",
        max_ticks=55,
        poll_interval=0,
        adapter_factory=lambda: adapter,
        model_resolver=lambda *args, **kwargs: source,
        learning_starter=lambda **kwargs: None,
        status_path=tmp_path / "status.json",
    )
    assert result.events_observed == 55
    assert "close" in calls
    assert adapter.order_calls == 0


def test_runtime_heartbeat_continues_during_quiet_market_and_stops_offline(tmp_path: Path) -> None:
    calls: list[str] = []
    adapter = _Adapter(calls)

    def quiet_stream(symbol, **kwargs):
        del kwargs
        yield Mt5Tick(symbol, START, 100, 101, 100.5, 1)
        time.sleep(4.0)

    adapter.stream_ticks = quiet_stream
    source = SimpleNamespace(
        predictor=_Predictor(),
        path=tmp_path / "active",
        refresh=lambda: None,
        last_refresh_error=None,
    )
    status_path = tmp_path / "status.json"
    result: list[object] = []
    thread = threading.Thread(
        target=lambda: result.append(
            run_operational(
                _config_for(tmp_path),
                model_root=tmp_path / "models",
                max_ticks=2,
                poll_interval=0,
                adapter_factory=lambda: adapter,
                model_resolver=lambda *args, **kwargs: source,
                learning_starter=lambda **kwargs: None,
                status_path=status_path,
            )
        )
    )
    thread.start()
    deadline = time.monotonic() + 3.0
    samples: list[float] = []
    while time.monotonic() < deadline and not status_path.exists():
        time.sleep(0.05)
    while thread.is_alive():
        if status_path.exists():
            payload = json.loads(status_path.read_text(encoding="utf-8"))
            if payload.get("runtime_status") == "ONLINE":
                samples.append(payload["heartbeat_epoch_utc"])
        time.sleep(0.5)
    thread.join(timeout=1.0)
    final = json.loads(status_path.read_text(encoding="utf-8"))
    assert len(set(samples)) >= 2
    assert final["runtime_status"] == "OFFLINE"
    assert result


def test_startup_adapter_failure_releases_ownership_and_stops_heartbeat(tmp_path) -> None:
    def fail_adapter():
        raise RuntimeError("adapter initialization failed")

    with pytest.raises(RuntimeError, match="adapter initialization"):
        run_operational(
            _config_for(tmp_path),
            model_root=tmp_path / "models",
            status_path=tmp_path / "status.json",
            adapter_factory=fail_adapter,
        )
    assert not (tmp_path / ".status.json.lock").exists()
    payload = json.loads((tmp_path / "status.json").read_text())
    assert payload["runtime_status"] == "OFFLINE"
