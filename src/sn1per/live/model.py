"""Shared ACTIVE resolution and transparent live model refresh."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..ml import ModelRegistry, PredictorLoadError, load_model_bundle


class LiveModelResolutionError(ValueError):
    """Raised when a live command cannot resolve a safe model bundle."""


@dataclass(slots=True)
class LiveModelSource:
    predictor: object
    path: Path
    explicit: bool
    registry: ModelRegistry | None = None
    last_refresh_error: str | None = None
    loader: Callable[[str | Path], object] = load_model_bundle
    _active_signature: tuple[int, int, int, int] | None = field(
        default=None, init=False, repr=False
    )

    def refresh(self) -> object | None:
        """Load a changed ACTIVE bundle; retain the current predictor on failure."""
        if self.explicit or self.registry is None:
            return None
        try:
            stat = self.registry.active_pointer.stat()
            signature = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
            if signature == self._active_signature and self.last_refresh_error is None:
                return None
            active = self.registry.active()
            if active is None:
                self.last_refresh_error = "ACTIVE pointer is unavailable"
                return None
            if active.resolve() == self.path.resolve():
                self._active_signature = signature
                self.last_refresh_error = None
                return None
            loaded = self.loader(active)
        except (PredictorLoadError, OSError, ValueError) as exc:
            self.last_refresh_error = str(exc)
            return None
        self.predictor = loaded
        self.path = active.resolve()
        self.last_refresh_error = None
        self._active_signature = signature
        return loaded


def resolve_live_model(
    model: str | Path | None,
    *,
    model_root: str | Path = "models",
    loader: Callable[[str | Path], object] = load_model_bundle,
    account_is_demo: bool | None = None,
) -> LiveModelSource:
    """Resolve explicit override or the one and only ACTIVE registry pointer."""
    if model is not None:
        path = Path(model)
        try:
            predictor = loader(path)
        except (PredictorLoadError, OSError, ValueError) as exc:
            raise LiveModelResolutionError(f"could not load requested model: {path}") from exc
        return LiveModelSource(predictor, path.resolve(), True, loader=loader)
    registry = ModelRegistry(model_root)
    active = registry.active()
    if active is None:
        raise LiveModelResolutionError(
            f"no ACTIVE model exists in {registry.root}; activate a candidate first"
        )
    selected = active
    if account_is_demo is False and _is_demo_exploration_bundle(active):
        previous = registry.previous_active()
        if previous is None:
            raise LiveModelResolutionError(
                "DEMO-only Intelligence V2 is active but no rollback model is available for REAL"
            )
        selected = previous
    try:
        predictor = loader(selected)
    except (PredictorLoadError, OSError, ValueError) as exc:
        raise LiveModelResolutionError(f"could not load model: {selected}") from exc
    # A REAL fallback is pinned for this process so a later DEMO pointer swap
    # cannot hot-swap V2 into a REAL session.
    if selected != active:
        return LiveModelSource(predictor, selected.resolve(), True, loader=loader)
    return LiveModelSource(predictor, active.resolve(), False, registry, loader=loader)


def _is_demo_exploration_bundle(path: Path) -> bool:
    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return (
        metadata.get("model_architecture") == "intelligence-v2"
        and metadata.get("promotion", {}).get("scope") == "DEMO_EXPLORATION"
    )
