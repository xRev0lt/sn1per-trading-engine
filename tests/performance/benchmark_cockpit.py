"""Measure isolated Streamlit state visibility using monotonic publisher-side timing."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from queue import Queue
from threading import Event, Thread

from benchmark_latency import ROOT, FakeApi, percentiles
from playwright.sync_api import sync_playwright

from sn1per.telemetry.model_live import ModelLiveReadModel, read_model_live


def pipeline_producer(publisher, count):
    """Exercise the shared live core with real inference and an isolated execution adapter."""
    from sn1per.adapters.mt5 import Mt5Adapter
    from sn1per.execution.live import LiveExecution
    from sn1per.live.background import BackgroundLane
    from sn1per.live.model import resolve_live_model
    from sn1per.live.observer import observe_live
    from sn1per.strategy import OpportunityLifecycle, Strategy

    fixture = runpy.run_path(str(ROOT / "tests/unit/test_t9.py"))
    pending, acknowledged, stop = Queue(maxsize=1), Event(), Event()
    errors, start = [], [0]
    ticks = fixture["_ticks"](count + 50)

    class Adapter(Mt5Adapter):
        def stream_ticks(self, symbol, **kwargs):
            for i, tick in enumerate(ticks):
                if stop.is_set():
                    break
                start[0] = time.perf_counter_ns()
                yield tick
                if i >= 50:
                    if not acknowledged.wait(20):
                        raise TimeoutError("browser did not acknowledge the cycle")
                    acknowledged.clear()

    def run():
        adapter = Adapter(FakeApi())
        lane = BackgroundLane("browser-explanation", coalesce=True, min_interval_seconds=0.1)
        try:
            adapter.connect()
            model = resolve_live_model(None, model_root=ROOT / "models").predictor
            execution = LiveExecution(adapter, "WING27")

            def publish(core):
                publisher.update_cycle(core)
                pending.put((core.prediction_id, start[0]))

            observe_live(
                adapter,
                "WING27",
                model,
                Strategy(),
                max_ticks=count + 50,
                duration_seconds=None,
                stop_event=stop,
                poll_interval=0,
                decision_handler=lambda e, p, d: execution.execute(p, d),
                lifecycle=OpportunityLifecycle(),
                cycle_handler=publish,
                cycle_sequence_start=publisher.last_cycle_sequence,
                explanation_lane=lane,
                enrichment_handler=publisher.enrich_cycle,
            )
        except Exception as exc:
            errors.append(exc)
        finally:
            lane.close()
            adapter.close()

    thread = Thread(target=run, name="browser-live-fixture", daemon=True)
    thread.start()
    return pending, acknowledged, stop, thread, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=60)
    parser.add_argument("--raf", action="store_true", help="Observe each browser animation frame")
    parser.add_argument("--pipeline", action="store_true", help="Measure shared live event to DOM")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = root / "config.yaml"
    config.write_text(
        f"storage:\n  data_dir: {root.as_posix()}\n  status_file: {root.as_posix()}/status.json\n"
    )
    source = read_model_live(args.seed).current_snapshot
    snapshot = replace(source, model_id="SYNTHETIC-latency", prediction_id="initial")
    publisher = ModelLiveReadModel(root / "model_live.json")
    for index in range(50):
        publisher.update(replace(snapshot, prediction_id=f"seed-{index}"))
    publisher.flush()
    app = Path("src/sn1per/cockpit/app.py").resolve()
    wrapper = root / "app.py"
    wrapper.write_text(
        "import runpy,time,html\nimport streamlit as st\n"
        "import sn1per.cockpit.model_live_view as view\n"
        "if not hasattr(view,'_latency_original'):\n"
        " view._latency_original=view.render_model_live_page\n"
        " def measured(*a,**kw):\n"
        "  t=time.perf_counter_ns();view._latency_original(*a,**kw)\n"
        "  elapsed=time.perf_counter_ns()-t\n"
        "  state=st.session_state.get('_model_live_displayed')\n"
        "  identity=state.current_snapshot.prediction_id if state and "
        "state.current_snapshot else ''\n"
        '  st.markdown(f\'<span data-latency-id="{html.escape(identity)}" '
        'data-render-ns="{elapsed}" style="display:none"></span>\','
        "unsafe_allow_html=True)\n"
        " view.render_model_live_page=measured\n"
        f"runpy.run_path({str(app)!r},run_name='__main__')\n",
        encoding="utf-8",
    )
    env = os.environ | {"SN1PER_COCKPIT_CONFIG": str(config)}
    log = (root / "server.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(wrapper),
            "--server.headless=true",
            "--server.port=8518",
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    samples, renders, enqueue = [], [], []
    explained_seen = False
    retained_explanation_checks = 0
    pipeline = None
    try:
        for _ in range(150):
            try:
                urllib.request.urlopen("http://127.0.0.1:8518/_stcore/health", timeout=1).close()
                break
            except OSError:
                if process.poll() is not None:
                    raise RuntimeError("Streamlit process terminated; inspect server.log")
                time.sleep(0.1)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.goto("http://127.0.0.1:8518")
            page.get_by_role("button", name="\u25b8 Model Live View", exact=True).click()
            page.locator("[data-latency-id]").wait_for(state="attached")
            if args.pipeline:
                pipeline = pipeline_producer(publisher, args.cycles)
            for index in range(args.cycles):
                if pipeline:
                    identity, started = pipeline[0].get(timeout=30)
                else:
                    identity = f"latency-{index:04d}"
                    time.sleep((index % 5) * 0.011)
                    started = time.perf_counter_ns()
                    publisher.update(replace(snapshot, prediction_id=identity))
                    enqueue.append(time.perf_counter_ns() - started)
                probe = page.locator(f'[data-latency-id="{identity}"]')
                if args.raf:
                    page.wait_for_function(
                        'id => document.querySelector(`[data-latency-id="${id}"]`)',
                        arg=identity,
                        polling="raf",
                        timeout=15000,
                    )
                else:
                    probe.wait_for(state="attached", timeout=15000)
                samples.append(time.perf_counter_ns() - started)
                renders.append(int(probe.get_attribute("data-render-ns")))
                # The visible banner abbreviates long IDs; the probe verifies the full identity.
                display_identity = (
                    identity if len(identity) <= 20 else identity[:9] + "…" + identity[-7:]
                )
                assert display_identity in page.locator(".ml-mode-banner").inner_text()
                assert not page.locator('[data-testid="stException"]').count()
                if pipeline:
                    brain = page.locator(".brain")
                    available = brain.get_attribute("data-available") == "true"
                    if explained_seen:
                        assert available, "completed graph disappeared during async enrichment"
                        retained_explanation_checks += 1
                    explained_seen = explained_seen or available
                    pipeline[1].set()
                if (index + 1) % 20 == 0:
                    print(f"visible_cycles={index + 1}", flush=True)
            page.screenshot(path=str(root / "model-live.png"))
            if pipeline:
                pipeline[3].join(30)
                assert not pipeline[3].is_alive() and not pipeline[4]
                publisher.flush()
                detail = read_model_live(publisher.path).current_snapshot
                assert detail.prediction_id == identity and detail.long_explanation is not None
                page.get_by_text("Explanation updating", exact=True).wait_for(state="hidden")
                page.get_by_text("Explanation graph unavailable", exact=True).wait_for(
                    state="hidden"
                )
                page.get_by_text("Inspect graph drivers", exact=True).wait_for()
                page.screenshot(path=str(root / "model-live-enriched.png"))
            browser.close()
    finally:
        if pipeline:
            pipeline[2].set()
            pipeline[1].set()
            pipeline[3].join(30)
            assert not pipeline[3].is_alive()
            assert not pipeline[4], pipeline[4]
        publisher.close()
        process.terminate()
        process.wait(timeout=10)
        log.close()
    report = {
        "retained_explanation_checks": retained_explanation_checks,
        "cycles": args.cycles,
        "observer": "animation_frame" if args.raf else "locator_backoff",
        "seed": str(args.seed),
        "event_to_cockpit_visible"
        if args.pipeline
        else "publisher_to_cockpit_visible": percentiles(samples),
        "fast_fragment_render": percentiles(renders),
        "publisher_enqueue": percentiles(enqueue),
        "measurement": "perf_counter_ns; latest state DOM plus end-of-fragment probe; "
        "includes transport/poll observation; isolated SYNTHETIC publisher",
    }
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
