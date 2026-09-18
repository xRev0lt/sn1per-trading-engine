from pathlib import Path

import pytest

from sn1per.live.model import LiveModelResolutionError, resolve_live_model
from sn1per.ml import ModelRegistry


class _Predictor:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.feature_names = ()


def test_active_resolution_and_hot_swap_use_one_pointer(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    registry = ModelRegistry(tmp_path / "models")
    registry.root.mkdir()
    registry.active_pointer.write_text(str(first.resolve()), encoding="utf-8")
    loaded = {first.resolve(): _Predictor("first"), second.resolve(): _Predictor("second")}
    source = resolve_live_model(None, model_root=registry.root, loader=loaded.__getitem__)
    assert source.predictor.model_id == "first"
    registry.active_pointer.write_text(str(second.resolve()), encoding="utf-8")
    assert source.refresh().model_id == "second"
    assert source.predictor.model_id == "second"


def test_failed_hot_swap_keeps_loaded_model(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "broken"
    first.mkdir()
    second.mkdir()
    registry = ModelRegistry(tmp_path / "models")
    registry.root.mkdir()
    registry.active_pointer.write_text(str(first.resolve()), encoding="utf-8")
    def loader(path):
        if Path(path) == first.resolve():
            return _Predictor("first")
        raise ValueError("broken")

    source = resolve_live_model(None, model_root=registry.root, loader=loader)
    registry.active_pointer.write_text(str(second.resolve()), encoding="utf-8")
    assert source.refresh() is None
    assert source.predictor.model_id == "first"
    assert source.last_refresh_error == "broken"


def test_explicit_override_does_not_read_or_change_active(tmp_path: Path) -> None:
    model = tmp_path / "override"
    model.mkdir()
    registry = ModelRegistry(tmp_path / "models")
    registry.root.mkdir()
    registry.active_pointer.write_text("unchanged", encoding="utf-8")
    source = resolve_live_model(
        model, model_root=registry.root, loader=lambda _: _Predictor("override")
    )
    assert source.explicit
    assert registry.active_pointer.read_text(encoding="utf-8") == "unchanged"
    assert source.refresh() is None


def test_missing_active_is_actionable(tmp_path: Path) -> None:
    with pytest.raises(LiveModelResolutionError, match="no ACTIVE model exists"):
        resolve_live_model(None, model_root=tmp_path / "models", loader=lambda _: _Predictor("x"))


def test_refresh_skips_unchanged_reads_but_detects_atomic_replacement(tmp_path, monkeypatch):
    import os

    first, second = tmp_path / "first", tmp_path / "other"
    first.mkdir()
    second.mkdir()
    registry = ModelRegistry(tmp_path / "models")
    registry.root.mkdir()
    registry.active_pointer.write_text(str(first))
    source = resolve_live_model(None, model_root=registry.root,
                                loader=lambda p: _Predictor(Path(p).name))
    source.refresh()
    calls = []
    original = source.registry.active

    def read():
        calls.append(1)
        return original()

    monkeypatch.setattr(source.registry, "active", read)
    for _ in range(100):
        assert source.refresh() is None
    assert not calls
    stamp = registry.active_pointer.stat()
    replacement = registry.root / "replacement"
    replacement.write_text(str(second))
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(registry.active_pointer)
    assert source.refresh().model_id == "other"
    assert calls == [1]
