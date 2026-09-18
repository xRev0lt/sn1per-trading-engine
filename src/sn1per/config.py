"""Validated application configuration for the Sn1per foundation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a Sn1per configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class InstrumentConfig:
    root: str = "WIN"


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    target_points: int = 50
    stop_points: int = 25
    long_threshold: float = 0.60
    short_threshold: float = 0.60


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    quantity: float = 1
    max_positions: int = 1
    demo_mode: str = "POST_FILL_STOPS"
    real_mode: str = "PRE_ATTACH_STOPS"

    def mode_for_account(self, demo_account: bool | None) -> str:
        """Resolve the configured execution path without identifying an account."""
        return self.demo_mode if demo_account is True else self.real_mode


@dataclass(frozen=True, slots=True)
class ExplorationConfig:
    enabled: bool = True
    min_probability: float = 0.52
    long_threshold: float | None = None
    short_threshold: float | None = None
    long_edge: float | None = None
    short_edge: float | None = None
    post_exit_cooldown_seconds: float = 2.0


@dataclass(frozen=True, slots=True)
class ModelConfig:
    active: str = "auto"


@dataclass(frozen=True, slots=True)
class StorageConfig:
    data_dir: Path = Path("data")
    status_file: Path = Path("sn1per_status.json")


@dataclass(frozen=True, slots=True)
class LearningConfig:
    minimum_real_experience: int = 1
    minimum_score_improvement: float = 0.02
    severe_regression_tolerance: float = 0.20


@dataclass(frozen=True, slots=True)
class Mt5Config:
    terminal: str = "auto"
    session_context_file: Path | None = None


@dataclass(frozen=True, slots=True)
class Config:
    instrument: InstrumentConfig
    strategy: StrategyConfig
    execution: ExecutionConfig
    exploration: ExplorationConfig
    model: ModelConfig
    storage: StorageConfig
    learning: LearningConfig
    mt5: Mt5Config


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a mapping")
    return value


def _positive(value: int | float, name: str) -> int | float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{name} must be positive")
    return value


def _non_negative(value: int | float, name: str) -> int | float:
    if not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"{name} must be non-negative")
    return value


def _probability(value: int | float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
        raise ConfigError(f"{name} must be between 0 and 1")
    return float(value)


def _execution_mode(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be PRE_ATTACH_STOPS or POST_FILL_STOPS")
    mode = value.strip().upper()
    if mode not in {"PRE_ATTACH_STOPS", "POST_FILL_STOPS"}:
        raise ConfigError(f"{name} must be PRE_ATTACH_STOPS or POST_FILL_STOPS")
    return mode


def _build(raw: dict[str, Any]) -> Config:
    instrument = _mapping(raw.get("instrument", {}), "instrument")
    strategy = _mapping(raw.get("strategy", {}), "strategy")
    execution = _mapping(raw.get("execution", {}), "execution")
    exploration = _mapping(raw.get("exploration", {}), "exploration")
    model = _mapping(raw.get("model", {}), "model")
    storage = _mapping(raw.get("storage", {}), "storage")
    learning = _mapping(raw.get("learning", {}), "learning")
    mt5 = _mapping(raw.get("mt5", {}), "mt5")

    root = instrument.get("root", "WIN")
    active = model.get("active", "auto")
    terminal = mt5.get("terminal", "auto")
    session_context_file = mt5.get("session_context_file")
    string_values = (
        (root, "instrument.root"),
        (active, "model.active"),
        (terminal, "mt5.terminal"),
    )
    for value, name in string_values:
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{name} must be a non-empty string")

    return Config(
        instrument=InstrumentConfig(root=root.strip()),
        strategy=StrategyConfig(
            target_points=int(
                _positive(strategy.get("target_points", 50), "strategy.target_points")
            ),
            stop_points=int(_positive(strategy.get("stop_points", 25), "strategy.stop_points")),
            long_threshold=_probability(
                strategy.get("long_threshold", 0.60), "strategy.long_threshold"
            ),
            short_threshold=_probability(
                strategy.get("short_threshold", 0.60), "strategy.short_threshold"
            ),
        ),
        execution=ExecutionConfig(
            quantity=float(_positive(execution.get("quantity", 1), "execution.quantity")),
            max_positions=int(
                _positive(execution.get("max_positions", 1), "execution.max_positions")
            ),
            demo_mode=_execution_mode(
                execution.get("demo_mode", "POST_FILL_STOPS"), "execution.demo_mode"
            ),
            real_mode=_execution_mode(
                execution.get("real_mode", "PRE_ATTACH_STOPS"), "execution.real_mode"
            ),
        ),
        exploration=ExplorationConfig(
            enabled=bool(exploration.get("enabled", True)),
            min_probability=_probability(
                exploration.get("min_probability", 0.52), "exploration.min_probability"
            ),
            long_threshold=(
                _probability(exploration["long_threshold"], "exploration.long_threshold")
                if exploration.get("long_threshold") is not None
                else None
            ),
            short_threshold=(
                _probability(exploration["short_threshold"], "exploration.short_threshold")
                if exploration.get("short_threshold") is not None
                else None
            ),
            long_edge=(
                _probability(exploration["long_edge"], "exploration.long_edge")
                if exploration.get("long_edge") is not None
                else None
            ),
            short_edge=(
                _probability(exploration["short_edge"], "exploration.short_edge")
                if exploration.get("short_edge") is not None
                else None
            ),
            post_exit_cooldown_seconds=float(
                _non_negative(
                    exploration.get("post_exit_cooldown_seconds", 2),
                    "exploration.post_exit_cooldown_seconds",
                )
            ),
        ),
        model=ModelConfig(active=active.strip()),
        storage=StorageConfig(
            data_dir=Path(str(storage.get("data_dir", "./data"))),
            status_file=Path(str(storage.get("status_file", "sn1per_status.json"))),
        ),
        learning=LearningConfig(
            minimum_real_experience=int(
                _positive(
                    learning.get("minimum_real_experience", 1) or 1,
                    "learning.minimum_real_experience",
                )
            )
            if learning.get("minimum_real_experience", 1) is not None
            else 1,
            minimum_score_improvement=float(
                _positive(
                    learning.get("minimum_score_improvement", 0.02),
                    "learning.minimum_score_improvement",
                )
            ),
            severe_regression_tolerance=float(
                _positive(
                    learning.get("severe_regression_tolerance", 0.20),
                    "learning.severe_regression_tolerance",
                )
            ),
        ),
        mt5=Mt5Config(
            terminal=terminal.strip(),
            session_context_file=(
                Path(str(session_context_file)) if session_context_file else None
            ),
        ),
    )


def load_config(path: str | Path = "sn1per.yaml") -> Config:
    """Load and validate a YAML configuration without creating runtime files."""
    config_path = Path(path)
    try:
        with config_path.open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    return _build(_mapping(raw, "configuration"))
