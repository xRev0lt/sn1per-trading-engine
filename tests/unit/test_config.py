from pathlib import Path

import pytest

from sn1per.config import ConfigError, load_config


def test_load_default_config() -> None:
    config = load_config("sn1per.yaml")

    assert config.instrument.root == "WIN"
    assert config.strategy.target_points == 50
    assert config.strategy.stop_points == 25
    assert config.storage.data_dir == Path("data")
    assert config.exploration.long_threshold == 0.38
    assert config.exploration.short_threshold == 0.32
    assert config.exploration.long_edge == 0.10
    assert config.exploration.short_edge == 0.10
    assert config.exploration.post_exit_cooldown_seconds == 2.0
    assert config.execution.demo_mode == "POST_FILL_STOPS"
    assert config.execution.real_mode == "PRE_ATTACH_STOPS"


def test_execution_modes_are_configurable_and_account_safe(tmp_path: Path) -> None:
    path = tmp_path / "modes.yaml"
    path.write_text(
        "execution:\n  demo_mode: pre_attach_stops\n  real_mode: post_fill_stops\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.execution.demo_mode == "PRE_ATTACH_STOPS"
    assert config.execution.real_mode == "POST_FILL_STOPS"
    assert config.execution.mode_for_account(True) == "PRE_ATTACH_STOPS"
    assert config.execution.mode_for_account(False) == "POST_FILL_STOPS"
    assert config.execution.mode_for_account(None) == "POST_FILL_STOPS"


def test_invalid_execution_mode_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid-mode.yaml"
    path.write_text("execution:\n  demo_mode: unsafe\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="PRE_ATTACH_STOPS or POST_FILL_STOPS"):
        load_config(path)


def test_invalid_probability_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text("strategy:\n  long_threshold: 1.5\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="between 0 and 1"):
        load_config(path)


def test_missing_config_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
