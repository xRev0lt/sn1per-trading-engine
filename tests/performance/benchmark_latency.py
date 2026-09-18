"""Explicit offline performance experiment; never connects to a terminal.

Run with python tests/performance/benchmark_latency.py --output runs/... --events 2000.
Uses the unchanged local model and real pipeline with an injected synthetic MT5 API.
Reported broker timings are fixture overhead, never claimed as real broker latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import runpy
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil

from sn1per.adapters.mt5 import Mt5Adapter
from sn1per.domain import Decision, DecisionSide, ExplanationSnapshot, Prediction
from sn1per.execution.accounting import LiveTradeAccounting
from sn1per.execution.live import LiveExecution
from sn1per.experience import ExperienceStore
from sn1per.features import FeatureEngine
from sn1per.live.background import BackgroundLane
from sn1per.live.model import resolve_live_model
from sn1per.ml.predictor import LoadedModel
from sn1per.runtime import run_operational
from sn1per.status import StatusBridge
from sn1per.strategy import OpportunityLifecycle, Strategy
from sn1per.telemetry import model_live

ROOT = Path(__file__).resolve().parents[2]
FakeApi = runpy.run_path(str(ROOT / "tests/unit/test_t10.py"))["FakeTradingMt5"]


def percentiles(values):
    ordered = sorted(values)

    def percentile(q):
        return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)] / 1e6

    return {
        "count": len(ordered),
        **{f"p{q}_ms": percentile(q / 100) if ordered else None for q in (50, 95, 99)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", type=int, default=2000)
    parser.add_argument("--action-fixture", action="store_true")
    parser.add_argument("--sample-limit", type=int, default=20000)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    samples = defaultdict(lambda: deque(maxlen=args.sample_limit))
    starts = OrderedDict()
    lanes, publishers, memory_samples, executions, cycles = [], [], [], [], []
    process = psutil.Process()
    hashes = {name: hashlib.sha256() for name in ("features", "prediction", "decision", "cycle")}

    def record(name, elapsed):
        samples[name].append(elapsed)

    def digest(name, value):
        hashes[name].update(json.dumps(value, sort_keys=True, default=str).encode())

    def timer(original, name, after=None):
        def wrapped(*a, **kw):
            started = time.perf_counter_ns()
            result = original(*a, **kw)
            record(name, time.perf_counter_ns() - started)
            if after:
                after(result, a, started)
            return result

        return wrapped

    class Api(FakeApi):
        event_index = 0

        def symbol_info_tick(self, symbol):
            index = self.event_index
            price = 100000 + (index % 90) * 0.25
            return SimpleNamespace(
                time_msc=1767225600000 + index * 1000,
                bid=price,
                ask=price + 0.25,
                last=price + 0.1,
                volume=1 + index % 5,
                flags=0,
            )

        def history_deals_get(self, *a):
            return ()

        def order_send(self, request):
            if args.action_fixture:
                stamp = datetime.fromtimestamp(
                    (1767225600000 + self.event_index * 1000) / 1000, tz=timezone.utc
                ).isoformat()
                record("event_to_order_send_LOCAL_FIXTURE", time.perf_counter_ns() - starts[stamp])
            return super().order_send(request)

    class Adapter(Mt5Adapter):
        def stream_ticks(self, symbol, **kw):
            for index in range(kw["max_ticks"]):
                self._api.event_index = index
                Api.event_index = index
                if args.action_fixture and index % 30 == 0:
                    self._api.positions.clear()  # simulate broker closure, never a live order
                tick = self.read_tick(symbol)
                starts[tick.timestamp_utc.isoformat()] = time.perf_counter_ns()
                if len(starts) > 4096:
                    starts.popitem(last=False)
                yield tick
                if (index + 1) % 500 == 0:
                    memory_samples.append(
                        {
                            "events": index + 1,
                            "rss_mb": process.memory_info().rss / 2**20,
                            "threads": process.num_threads(),
                            "recent_event_to_action": percentiles(
                                list(samples["event_to_final_action"])[-500:]
                            ),
                        }
                    )
                    print(f"events={index + 1}", flush=True)

    source = resolve_live_model(None, model_root=ROOT / "models")
    model_files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.path.iterdir()
        if p.is_file()
    }
    config = output / "config.yaml"
    config.write_text(
        f"storage:\n  data_dir: {output.as_posix()}/data\n"
        f"  status_file: {output.as_posix()}/status.json\n",
        encoding="utf-8",
    )
    import sn1per.live.observer as observer

    original_store_init = ExperienceStore.__init__
    original_lane_init = BackgroundLane.__init__
    original_publisher_init = model_live.ModelLiveReadModel.__init__

    def lane_init(self, *a, **kw):
        original_lane_init(self, *a, **kw)
        lanes.append(self)

    def publisher_init(self, *a, **kw):
        original_publisher_init(self, *a, **kw)
        publishers.append(self)

    def synthetic_store(self, *a, **kw):
        kw["origin"] = "SYNTHETIC"
        original_store_init(self, *a, **kw)

    def feature_done(result, args, started):
        digest(
            "features",
            (result.timestamp_utc, result.numeric_features, sorted(result.quality_flags)),
        )

    def prediction_done(result, args, started):
        digest("prediction", (result.prediction_id, result.p_long, result.p_short))

    def signal_done(result, args, started):
        digest("decision", (result.timestamp_utc, result.side, result.reason_codes))
        start = starts.get(result.timestamp_utc.isoformat())
        if start:
            record("event_to_model_signal", time.perf_counter_ns() - start)

    def execution_done(result, args, started):
        if args_action_fixture:
            executions.append((result.prediction_id, result.status.value))
        start = starts.get(args[1].timestamp_utc.isoformat())
        if start:
            record("event_to_final_action", time.perf_counter_ns() - start)

    def published(result, args, started):
        payload = args[1]
        cycle = payload.get("current_cycle") or {}
        start = starts.get(cycle.get("prediction_timestamp_utc"))
        if start:
            record("event_to_telemetry_published", time.perf_counter_ns() - start)

    def cycle_done(result, args, started):
        cycle = args[1]
        if args_action_fixture:
            cycles.append((cycle.prediction_id, cycle.execution_status, cycle.final_action))
        digest(
            "cycle",
            (
                cycle.cycle_sequence,
                cycle.prediction_id,
                cycle.p_long,
                cycle.p_short,
                cycle.model_signal,
                cycle.final_action,
                cycle.block_reason,
                cycle.execution_status,
            ),
        )

    args_action_fixture = args.action_fixture
    with ExitStack() as stack:
        if args.action_fixture:
            import sn1per.runtime as runtime_module

            class FixtureClock(datetime):
                @classmethod
                def now(cls, tz=None):
                    return datetime.fromtimestamp(1767225600 + Api.event_index, tz=timezone.utc)

            stack.enter_context(patch.object(runtime_module, "datetime", FixtureClock))
        stack.enter_context(patch.object(ExperienceStore, "__init__", synthetic_store))
        stack.enter_context(patch.object(BackgroundLane, "__init__", lane_init))
        stack.enter_context(patch.object(model_live.ModelLiveReadModel, "__init__", publisher_init))
        if args.action_fixture:

            def synthetic_prediction(self, snapshot):
                index = int(snapshot.timestamp_utc.timestamp()) % 30
                p_long, p_short = (
                    (0.95, 0.05) if index < 10 else (0.05, 0.95) if index < 20 else (0.5, 0.5)
                )
                return Prediction(
                    snapshot.timestamp_utc, p_long, p_short, self.model_id, "features-v0"
                )

            stack.enter_context(patch.object(LoadedModel, "predict", synthetic_prediction))
            stack.enter_context(patch.object(LoadedModel, "explain", lambda *a: (None, None)))
        targets = [
            (observer, "tick_to_market_event", "market_event_construction", None),
            (Mt5Adapter, "read_tick", "mt5_poll_acquisition_fixture", None),
            (FeatureEngine, "update", "feature_update", feature_done),
            (LoadedModel, "predict", "prediction", prediction_done),
            (LoadedModel, "explain", "explanation", None),
            (Strategy, "decide", "strategy", signal_done),
            (OpportunityLifecycle, "evaluate", "lifecycle", None),
            (LiveExecution, "execute", "execution", execution_done),
            (LiveTradeAccounting, "reconcile", "position_accounting_reconciliation", None),
            (ExperienceStore, "_append", "persistence_append_fsync", None),
            (ExperienceStore, "mature_batch", "label_maturation", None),
            (ExperienceStore, "_flush_appends", "persistence_batch_fsync", None),
            (StatusBridge, "write", "status_publication", None),
            (model_live.ModelLiveReadModel, "update_cycle", "telemetry_enqueue", cycle_done),
            (model_live, "_atomic_write", "telemetry_atomic_publication", published),
        ]
        for owner, name, label, callback in targets:
            stack.enter_context(
                patch.object(owner, name, timer(getattr(owner, name), label, callback))
            )
        original = ExplanationSnapshot.from_prediction
        stack.enter_context(
            patch.object(
                ExplanationSnapshot,
                "from_prediction",
                staticmethod(timer(original, "explanation_graph_construction")),
            )
        )
        started, cpu_started = time.perf_counter(), time.process_time()
        result = run_operational(
            config,
            model_root=output / "registry",
            max_ticks=args.events,
            poll_interval=0,
            status_path=output / "status.json",
            adapter_factory=lambda: Adapter(Api()),
            model_resolver=lambda *a, **kw: source,
            learning_starter=lambda *a, **kw: None,
        )
        elapsed = time.perf_counter() - started
        cpu = time.process_time() - cpu_started
    path = output / "data/model_live.json"
    # Count on-disk authoritative evidence after all workers have drained.
    persisted = {}
    for stream in (
        "market_events",
        "feature_snapshots",
        "predictions",
        "decisions",
        "opportunities",
        "executions",
        "lifecycle",
        "labels",
        "explanations",
    ):
        record_path = output / f"data/experience/{stream}.jsonl"
        if record_path.exists():
            with record_path.open(encoding="utf-8") as handle:
                persisted[stream] = sum(1 for _ in handle)
    if args.action_fixture:
        assert [(p, s) for p, s, _ in cycles] == executions
        record_path = output / "data/experience/executions.jsonl"
        with record_path.open(encoding="utf-8") as handle:
            recorded = [json.loads(line) for line in handle]
        assert [(r["prediction_id"], r["status"]) for r in recorded] == executions
    for mode in (True, "summary", False):
        for _ in range(100):
            t = time.perf_counter_ns()
            model_live.read_model_live(path, include_history=mode)
            record(f"model_live_read_{mode}", time.perf_counter_ns() - t)
    # Broker boundary timings use the real local adapter with a deterministic fake API.
    # Fixed LONG predictions belong only to this execution fixture, not the model workload.
    api = FakeApi()
    adapter = Mt5Adapter(api)
    adapter.connect()
    execution = LiveExecution(adapter, "WING27")
    send_start = 0
    original_check, original_send = api.order_check, api.order_send

    def check(request):
        record("execution_preparation", time.perf_counter_ns() - send_start)
        return timer(original_check, "order_check_FIXTURE")(request)

    def send(request):
        record("local_pre_order_send", time.perf_counter_ns() - send_start)
        return timer(original_send, "order_send_FIXTURE")(request)

    api.order_check, api.order_send = check, send
    for index in range(1000):
        api.positions.clear()
        stamp = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index)
        prediction = Prediction(stamp, 0.9, 0.1, "SYNTHETIC-execution", "features-v0")
        decision = Decision(stamp, DecisionSide.LONG, 0.9)
        send_start = time.perf_counter_ns()
        result = execution.execute(prediction, decision)
        record("execution_with_reconciliation", time.perf_counter_ns() - send_start)
        assert result.status.value == "ACCEPTED"
    adapter.close()
    report = {
        "events": args.events,
        "sample_limit_per_stage": args.sample_limit,
        "workload": "SYNTHETIC action fixture"
        if args.action_fixture
        else "unchanged ACTIVE inference",
        "memory_samples": memory_samples,
        "persisted_records": persisted,
        "queues": [
            {
                "name": lane._thread.name,
                "capacity": lane.capacity,
                "high_water": lane.high_water,
                "submitted": lane.submitted,
                "completed": lane.completed,
                "superseded": lane.superseded,
                "backpressure_ms": lane.backpressure_ns / 1e6,
                "pending_after_drain": len(lane._pending),
            }
            for lane in lanes
        ],
        "bounded_telemetry": [
            {
                "history": len(p._history),
                "encoded_entries": len(p._encoded_entries),
                "pending": p._pending is not None,
            }
            for p in publishers
        ],
        "fixture_final_actions": sorted({c[2] for c in cycles}),
        "duration_seconds": elapsed,
        "cpu_seconds": cpu,
        "cpu_one_core_percent": 100 * cpu / elapsed,
        "model_files_sha256": model_files,
        "semantic_sha256": {name: value.hexdigest() for name, value in hashes.items()},
        "stages": {name: percentiles(values) for name, values in sorted(samples.items())},
        "broker_latency": "UNAVAILABLE: isolated synthetic API, no terminal connection",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
