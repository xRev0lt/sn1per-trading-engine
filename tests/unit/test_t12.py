import json

from typer.testing import CliRunner

from sn1per.adapters.mt5 import Mt5Adapter
from sn1per.cli import app
from tests.unit.test_mt5_adapter import FakeMt5


def test_status_integrates_config_and_dynamic_mt5_readiness(monkeypatch) -> None:
    fake = FakeMt5()
    monkeypatch.setattr("sn1per.cli.Mt5Adapter", lambda: Mt5Adapter(fake))

    result = CliRunner().invoke(app, ["status"])

    assert result.exit_code == 0, result.stdout
    report = json.loads(result.stdout)
    assert report["status"] == "READY"
    assert report["configuration"]["instrument_root"] == "WIN"
    assert report["configuration"]["demo_execution_mode"] == "POST_FILL_STOPS"
    assert report["configuration"]["real_execution_mode"] == "PRE_ATTACH_STOPS"
    assert report["mt5"]["selected_symbol"] == "WIN-A"
    assert report["mt5"]["execution_mode"] == "PRE_ATTACH_STOPS"
    assert "account" not in result.stdout.lower()
    assert "login" not in result.stdout.lower()


def test_status_without_mt5_reports_degraded_without_blocking_the_cli(monkeypatch) -> None:
    class Unavailable:
        def connect(self):
            raise RuntimeError("terminal unavailable")

        def close(self):
            pass

    monkeypatch.setattr("sn1per.cli.Mt5Adapter", Unavailable)
    result = CliRunner().invoke(app, ["status"])

    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["status"] == "DEGRADED"
    assert "terminal unavailable" in report["error"]
