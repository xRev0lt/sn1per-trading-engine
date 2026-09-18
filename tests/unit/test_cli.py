import json

from typer.testing import CliRunner

from sn1per.cli import app


def test_cli_config_check() -> None:
    result = CliRunner().invoke(app, ["config-check"])

    assert result.exit_code == 0
    assert "valid configuration" in result.stdout


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.startswith("sn1per ")


def test_cli_status_bridge_reports_one_authoritative_path(tmp_path) -> None:
    status_path = tmp_path / "status.json"
    config_path = tmp_path / "sn1per.yaml"
    config_path.write_text(
        f"storage:\n  status_file: {status_path.as_posix()}\n", encoding="utf-8"
    )
    result = CliRunner().invoke(app, ["status-bridge", "--config", str(config_path)])

    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["python_status_path"] == str(status_path.resolve())
    assert report["ea_status_path"] == str(status_path.resolve())
    assert report["exists"] is False
    assert report["liveness"] == "OFFLINE"
