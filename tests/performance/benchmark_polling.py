"""Measure the actual polling loop against a distinct/duplicate synthetic tick source."""

import argparse
import json
import time
from pathlib import Path
from threading import Event

from benchmark_latency import FakeApi, percentiles

from sn1per.adapters.mt5 import Mt5Adapter


def measure(work_seconds):
    polls, waits, processing = [], [], []

    class Api(FakeApi):
        def symbol_info_tick(self, symbol):
            tick = super().symbol_info_tick(symbol)
            tick.time_msc += len(polls) // 2
            polls.append(time.perf_counter_ns())
            return tick

    class Stop(Event):
        def wait(self, timeout=None):
            started = time.perf_counter_ns()
            result = super().wait(timeout)
            waits.append(time.perf_counter_ns() - started)
            return result

    adapter = Mt5Adapter(Api())
    adapter.connect()
    started, cpu = time.perf_counter(), time.process_time()
    events = 0
    for _ in adapter.stream_ticks("WING27", stop_event=Stop(), poll_interval=0.1, max_ticks=30):
        before = time.perf_counter_ns()
        time.sleep(work_seconds)  # represent measured downstream wall time, never live busy-spin
        processing.append(time.perf_counter_ns() - before)
        events += 1
    elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu
    adapter.close()
    return {
        "downstream_seconds": work_seconds,
        "polls": len(polls),
        "events": events,
        "events_per_poll": events / len(polls),
        "duplicates": len(polls) - events,
        "poll_gap": percentiles([b - a for a, b in zip(polls, polls[1:])]),
        "elapsed_seconds": elapsed,
        "sleep_seconds": sum(waits) / 1e9,
        "downstream_wall_seconds": sum(processing) / 1e9,
        "cpu_one_core_percent": 100 * cpu / elapsed,
        "broker_latency": "UNAVAILABLE: synthetic API only",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = [measure(work) for work in (0.005, 0.08)]
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
