"""Isolated browser measurements for the actual Model Brain renderer; no broker access."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from sn1per.cockpit.model_live_view import _activation_graph_payload, _graph_document
from sn1per.telemetry import read_model_live


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    payload = _activation_graph_payload(read_model_live(args.source))
    payload["status"] = "ONLINE"
    payload["mode"] = "LIVE"
    document = _graph_document(payload)
    update_times = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1150, "height": 480})
        session = browser.new_browser_cdp_session()

        def cpu():
            return sum(
                p["cpuTime"] for p in session.send("SystemInfo.getProcessInfo")["processInfo"]
            )

        page.set_content(
            '<body style="margin:0"><iframe id="host" '
            'style="border:0;width:100%;height:480px"></iframe></body>'
        )

        def mount():
            page.evaluate(
                "doc => new Promise(resolve => {const f=document.querySelector('iframe');"
                "f.onload=resolve;f.srcdoc=doc})",
                document,
            )

        mount()
        frame = page.frames[1]
        frame.wait_for_selector("svg .node")
        incremental = frame.evaluate("typeof window.updateBrain === 'function'")
        page.evaluate(
            "window.originalSvg = document.querySelector('iframe')"
            ".contentDocument.querySelector('svg')"
        )
        cpu_start, wall_start = cpu(), time.perf_counter()
        for index in range(100):
            started = time.perf_counter_ns()
            if incremental:
                frame.evaluate("data => window.updateBrain(data)", payload)
            else:
                mount()
            frame.evaluate("() => new Promise(resolve => requestAnimationFrame(resolve))")
            update_times.append((time.perf_counter_ns() - started) / 1e6)
            time.sleep(0.05)
        duration = time.perf_counter() - wall_start
        cpu_seconds = cpu() - cpu_start
        same_svg = page.evaluate(
            "window.originalSvg === document.querySelector('iframe')"
            ".contentDocument.querySelector('svg')"
        )
        behavior = {}
        if incremental:
            behavior = frame.evaluate(
                """data => {
                  const host=document.querySelector('.brain');
                  const svg=host.querySelector('svg');
                  const retained=[...svg.querySelectorAll('.node')];
                  const positions=retained.map(n=>n.getAttribute('transform'));
                  window.updateBrain({...data,nodes:[...data.nodes].reverse()});
                  const stable=retained.every((n,i)=>n.isConnected &&
                    n.getAttribute('transform')===positions[i]);
                  window.updateBrain({...data,available:false,nodes:[],edges:[]});
                  const pending=retained.every(n=>n.isConnected) &&
                    getComputedStyle(host.querySelector('.brain-nodes')).visibility==='hidden';
                  window.updateBrain({...data,status:'OFFLINE'});
                  const offline=host.getAnimations({subtree:true}).every(a=>
                    a.playState!=='running');
                  window.updateBrain({...data,status:'STALE'});
                  const stale=host.getAnimations({subtree:true}).every(a=>
                    a.playState!=='running');
                  retained[0].focus();
                  const tooltip=host.querySelector('.brain-tip').textContent
                    .includes(data.prediction_id);
                  window.updateBrain(data);
                  return {stable_positions:stable,pending_retains_nodes:pending,
                    offline_pauses:offline,stale_pauses:stale,keyboard_identity:tooltip,
                    retained_svg:svg===host.querySelector('svg')};
                }""",
                payload,
            )
            assert all(behavior.values()), behavior
        report = {
            "behavior": behavior,
            "updates": len(update_times),
            "incremental": incremental,
            "same_svg": same_svg,
            "payload_bytes": len(json.dumps(payload, separators=(",", ":")).encode()),
            "document_bytes": len(document.encode()),
            "dom_nodes": frame.locator("*").count(),
            "svg_nodes": frame.locator("svg *").count(),
            "browser_cpu_seconds": cpu_seconds,
            "duration_seconds": duration,
            "browser_cpu_one_core_percent": 100 * cpu_seconds / duration,
            "update_to_animation_frame_ms": {
                f"p{q}": sorted(update_times)[int(len(update_times) * q / 100) - 1]
                for q in (50, 95, 99)
            },
            "measurement": (
                "Playwright call through next animation frame; "
                "CPU sums isolated Chrome processes"
            ),
        }
        page.screenshot(path=str(args.output / "brain.png"))
        browser.close()
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
