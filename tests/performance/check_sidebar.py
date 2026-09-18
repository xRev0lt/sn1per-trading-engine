"""Manual native-browser sidebar regression check; never starts the trading runtime."""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = output / "config.yaml"
    config.write_text(
        f"storage:\n  data_dir: {output.as_posix()}\n"
        f"  status_file: {output.as_posix()}/status.json\n"
    )
    log = (output / "server.log").open("w")
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/sn1per/cockpit/app.py",
         "--server.headless=true", "--server.port=8521"],
        env=os.environ | {"SN1PER_COCKPIT_CONFIG": str(config)},
        stdout=log, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    results = []
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen("http://127.0.0.1:8521/_stcore/health", timeout=1).close()
                break
            except OSError:
                time.sleep(.1)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            for width, height in [(1920, 1080), (1440, 900)]:
                page = browser.new_page(viewport={"width": width, "height": height})
                page.goto("http://127.0.0.1:8521")
                route = page.get_by_role("button", name="\u25b8 Model Live View", exact=True)
                route.click()
                expect(page.locator(".ml-mode-banner")).to_be_visible()
                collapse = page.get_by_test_id("stSidebarCollapseButton").get_by_role("button")
                reopen = page.get_by_test_id("stExpandSidebarButton")
                for attempt in range(3):
                    collapse.click()
                    expect(reopen).to_be_visible()
                    if attempt == 0:
                        page.screenshot(path=str(output / f"collapsed-{width}.png"))
                    reopen.click()
                    expect(route).to_be_visible()
                    expect(page.locator(".ml-mode-banner")).to_be_visible()
                collapse.click()
                reopen.focus()
                page.keyboard.press("Enter")
                expect(route).to_be_visible()
                assert page.get_by_test_id("stException").count() == 0
                page.screenshot(path=str(output / f"expanded-{width}.png"))
                results.append({"width": width, "height": height,
                                "mouse_cycles": 3, "keyboard_reopen": True,
                                "route_preserved": True, "exceptions": 0})
                page.close()
            browser.close()
        (output / "report.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))
    finally:
        server.terminate()
        server.wait(timeout=15)
        log.close()


if __name__ == "__main__":
    main()
