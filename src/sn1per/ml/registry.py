"""Atomic local registry for versioned offline model artifacts."""

from __future__ import annotations

import json
import logging
import re
import shutil
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Iterable
from uuid import uuid4

from ..features.schema import feature_schema
from ..labels.contracts import LABEL_SCHEMA_VERSION
from .dataset import DATASET_SCHEMA_VERSION, BinaryDataset
from .predictor import TrainedModel


class RegistryError(ValueError):
    """Raised when a model version cannot be safely registered."""


_SAFE_MODEL_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_LOGGER = logging.getLogger("sn1per.registry")


class ModelRegistry:
    """Write model packages without overwriting an existing version."""

    def __init__(self, root: str | Path = "models") -> None:
        self.root = Path(root)

    @property
    def active_pointer(self) -> Path:
        return self.root / "ACTIVE"

    @property
    def previous_pointer(self) -> Path:
        return self.root / "PREVIOUS_ACTIVE"

    @property
    def telemetry_path(self) -> Path:
        return self.root / "lifecycle.jsonl"

    def register(
        self,
        models: Iterable[TrainedModel],
        datasets: Iterable[BinaryDataset],
        *,
        model_id: str,
        maturity: str = "CANDIDATE",
        origin_counts: dict[str, dict[str, int]] | None = None,
        known_limitations: tuple[str, ...] = (),
    ) -> Path:
        if not _SAFE_MODEL_ID.fullmatch(model_id):
            raise RegistryError("model_id contains unsupported path characters")
        model_list = tuple(models)
        dataset_list = tuple(datasets)
        if not model_list:
            raise RegistryError("at least one trained model is required")
        if {model.side for model in model_list} != {model.side for model in dataset_list}:
            raise RegistryError("registered models and datasets must have matching sides")
        destination = self.root / f"sn1per_{model_id}"
        if destination.exists():
            raise RegistryError(f"model version already exists: {destination}")

        temporary = self.root / f".{model_id}.tmp-{uuid4().hex}"
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            temporary.mkdir()
            metadata = self._metadata(
                model_list,
                dataset_list,
                model_id,
                maturity=maturity,
                origin_counts=origin_counts,
                known_limitations=known_limitations,
            )
            for model in model_list:
                model.predictor.estimator.save_model(temporary / f"{model.side.value.lower()}.ubj")
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
            )
            if destination.exists():
                raise RegistryError(f"model version already exists: {destination}")
            temporary.rename(destination)
            self._record_event(
                {
                    "event": "REGISTERED",
                    "model_id": model_id,
                    "lifecycle": "CANDIDATE",
                }
            )
        except Exception:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise
        return destination

    def activate(
        self,
        candidate: str | Path,
        *,
        reason: str = "explicit_activation",
        score: float | None = None,
        real_examples: int = 0,
        evaluation: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically point the live loader at a validated candidate bundle."""
        path = Path(candidate).resolve()
        metadata_path = path / "metadata.json"
        if not path.is_dir() or not metadata_path.is_file():
            raise RegistryError("candidate model bundle is missing metadata")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryError("candidate metadata is unreadable") from exc
        try:
            feature_schema(str(metadata.get("feature_schema_version")))
        except ValueError as exc:
            raise RegistryError("candidate feature schema is incompatible") from exc
        if metadata.get("dataset_schema_version") != DATASET_SCHEMA_VERSION:
            raise RegistryError("candidate dataset schema is incompatible")
        sides = set(metadata.get("sides", ()))
        if sides != {"LONG", "SHORT"}:
            raise RegistryError("candidate must contain LONG and SHORT models")
        if metadata.get("model_architecture") == "intelligence-v2":
            if metadata.get("bundle_schema_version") != "intelligence-v2-bundle-v1":
                raise RegistryError("candidate Intelligence V2 bundle schema is incompatible")
            for component, artifact in (
                ("directional", "long.ubj"),
                ("directional", "short.ubj"),
                ("confidence", "confidence.ubj"),
            ):
                if not (path / component / artifact).is_file():
                    raise RegistryError(f"candidate is missing V2 {component} artifact {artifact}")
            if not (path / "feature_ownership.json").is_file():
                raise RegistryError("candidate is missing V2 feature ownership metadata")
        else:
            for side in sides:
                if not (path / f"{side.lower()}.ubj").is_file():
                    raise RegistryError(f"candidate is missing {side} model artifact")
        self.root.mkdir(parents=True, exist_ok=True)
        old = (
            self.active_pointer.read_text(encoding="utf-8").strip()
            if self.active_pointer.exists()
            else ""
        )
        old_id = self._model_id(Path(old)) if old else None
        temporary = self.root / f".ACTIVE.tmp-{uuid4().hex}"
        try:
            temporary.write_text(str(path) + "\n", encoding="utf-8")
            temporary.replace(self.active_pointer)
            if old:
                self.previous_pointer.write_text(old + "\n", encoding="utf-8")
            self._record_event(
                {
                    "event": "ACTIVATED",
                    "model_id": metadata["model_id"],
                    "previous_model_id": old_id,
                    "active_model_before": old_id,
                    "active_model_after": metadata["model_id"],
                    "promotion_score": score,
                    "promotion_reason": reason,
                    "evaluation": evaluation or {},
                    "real_examples_since_previous_activation": real_examples,
                }
            )
        except Exception:
            if temporary.exists():
                temporary.unlink()
            raise
        return path

    def archive(
        self,
        candidate: str | Path,
        *,
        reason: str,
        score: float | None = None,
        evaluation: dict[str, Any] | None = None,
    ) -> Path:
        """Record ARCHIVED without mutating the immutable candidate bundle."""
        path = Path(candidate).resolve()
        metadata = self._read_metadata(path)
        self.root.mkdir(parents=True, exist_ok=True)
        active_path = self.active()
        active_id = self._model_id(active_path) if active_path else None
        self._record_event(
            {
                "event": "ARCHIVED",
                "model_id": metadata["model_id"],
                "active_model_before": active_id,
                "active_model_after": active_id,
                "promotion_score": score,
                "promotion_reason": reason,
                "evaluation": evaluation or {},
            }
        )
        return path

    def telemetry(self) -> tuple[dict[str, Any], ...]:
        if not self.telemetry_path.exists():
            return ()
        records: list[dict[str, Any]] = []
        lines = self.telemetry_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            decoder = json.JSONDecoder()
            cursor = 0
            while cursor < len(line):
                try:
                    record, end = decoder.raw_decode(line, cursor)
                except json.JSONDecodeError:
                    _LOGGER.warning(
                        "ignored malformed optional lifecycle record",
                        extra={
                            "event": "malformed_jsonl",
                            "stream": "lifecycle.jsonl",
                            "line": line_number,
                        },
                    )
                    break
                if isinstance(record, dict):
                    records.append(record)
                cursor = end
                while cursor < len(line) and line[cursor].isspace():
                    cursor += 1
        return tuple(records)

    def lifecycle_summary(self) -> dict[str, Any]:
        summary = _lifecycle_projection(str(self.telemetry_path.resolve())).read()
        latest_candidate = summary.get("latest_candidate_id")
        latest = summary.get("activation")
        try:
            active_path = self.active()
        except (RegistryError, OSError, UnicodeError):
            active_path = None
        lifetime = None
        if latest and latest.get("timestamp_utc"):
            try:
                timestamp = datetime.fromisoformat(latest["timestamp_utc"])
                lifetime = max(0.0, (datetime.now(timezone.utc) - timestamp).total_seconds())
            except (ValueError, TypeError):
                lifetime = None
        return {
            "active_model_id": self._model_id(active_path) if active_path else None,
            "previous_model_id": latest.get("previous_model_id") if latest else None,
            "latest_candidate_id": latest_candidate,
            "activation_timestamp": latest.get("timestamp_utc") if latest else None,
            "promotion_score": latest.get("promotion_score") if latest else None,
            "promotion_reason": latest.get("promotion_reason") if latest else None,
            "new_real_examples_since_previous_promotion": (
                latest.get("real_examples_since_previous_activation", 0) if latest else 0
            ),
            "current_model_lifetime_seconds": lifetime,
            "total_promotion_count": summary.get("activations", 0),
            "candidate_archive_rejection_count": summary.get("archives", 0),
            "last_lifecycle_result": summary.get("terminal"),
        }

    def _record_event(self, event: dict[str, Any]) -> None:
        payload = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **event}
        temporary = self.telemetry_path.with_name(f".{self.telemetry_path.name}.tmp-{uuid4().hex}")
        if self.telemetry_path.exists():
            existing = self.telemetry_path.read_bytes()
        else:
            existing = b""
        try:
            temporary.write_bytes(existing + (json.dumps(payload, sort_keys=True) + "\n").encode())
            temporary.replace(self.telemetry_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _read_metadata(path: Path) -> dict[str, Any]:
        try:
            return json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryError("model metadata is unreadable") from exc

    @classmethod
    def _model_id(cls, path: Path) -> str | None:
        if not path:
            return None
        try:
            return str(cls._read_metadata(path)["model_id"])
        except (RegistryError, KeyError, TypeError):
            return None

    def active(self) -> Path | None:
        if not self.active_pointer.exists():
            return None
        path = Path(self.active_pointer.read_text(encoding="utf-8").strip())
        if not path.is_dir():
            raise RegistryError("active model pointer references a missing bundle")
        return path

    def previous_active(self) -> Path | None:
        if not self.previous_pointer.exists():
            return None
        path = Path(self.previous_pointer.read_text(encoding="utf-8").strip())
        return path if path.is_dir() else None

    def load_active(self):
        """Load the model selected by the atomic pointer at call time."""
        path = self.active()
        if path is None:
            raise RegistryError("no ACTIVE model has been selected")
        from .predictor import load_model_bundle

        return load_model_bundle(path)

    @staticmethod
    def _metadata(
        models: tuple[TrainedModel, ...],
        datasets: tuple[BinaryDataset, ...],
        model_id: str,
        *,
        maturity: str = "CANDIDATE",
        origin_counts: dict[str, dict[str, int]] | None = None,
        known_limitations: tuple[str, ...] = (),
    ) -> dict[str, object]:
        sessions = sorted({session for dataset in datasets for session in dataset.session_ids})
        timestamps = [timestamp for dataset in datasets for timestamp in dataset.timestamps_utc]
        return {
            "registry_schema_version": "registry-v0",
            "model_id": model_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "feature_schema_version": datasets[0].feature_schema_version,
            "label_schema_version": LABEL_SCHEMA_VERSION,
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "feature_names": list(datasets[0].feature_names),
            "training_schema": list(datasets[0].training_schema),
            "training_sessions": sessions,
            "training_window": {
                "first_timestamp_utc": min(timestamps).isoformat() if timestamps else None,
                "last_timestamp_utc": max(timestamps).isoformat() if timestamps else None,
            },
            "models": {
                model.side.value: {
                    "seed": model.seed,
                    "parameters": model.parameters,
                    "sample_counts": model.sample_counts,
                    "class_counts": model.class_counts,
                    "metrics": model.metrics,
                }
                for model in sorted(models, key=lambda item: item.side.value)
            },
            "sides": [
                side.value
                for side in sorted((model.side for model in models), key=lambda x: x.value)
            ],
            "promotion": {"active": False, "explicit": True},
            "lifecycle": "CANDIDATE",
            "maturity": maturity,
            "origin_counts": origin_counts or {},
            "known_limitations": list(known_limitations),
        }


class _LifecycleProjection:
    """Constant-size incremental projection shared by short-lived registry handles."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.offset = 0
        self.signature: tuple[int, int] | None = None
        self.anchor = b""
        self.values: dict[str, Any] = {}
        self.lock = Lock()

    def read(self) -> dict[str, Any]:
        with self.lock:
            try:
                stat = self.path.stat()
                signature = (stat.st_size, stat.st_mtime_ns)
                if signature == self.signature:
                    return dict(self.values)
                with self.path.open("rb") as handle:
                    handle.seek(max(0, self.offset - len(self.anchor)))
                    prefix_changed = handle.read(len(self.anchor)) != self.anchor
                    if stat.st_size < self.offset or prefix_changed:
                        self.offset = 0
                        self.values = {}
                    handle.seek(self.offset)
                    for line in handle:
                        if not line.endswith(b"\n"):
                            break
                        self.offset += len(line)
                        decoder = json.JSONDecoder()
                        text = line.decode("utf-8-sig", errors="replace").strip()
                        while text:
                            try:
                                event, end = decoder.raw_decode(text)
                            except json.JSONDecodeError:
                                break
                            text = text[end:].lstrip()
                            if not isinstance(event, dict):
                                continue
                            kind = event.get("event")
                            if kind == "REGISTERED":
                                self.values["latest_candidate_id"] = event.get("model_id")
                            elif kind == "ACTIVATED":
                                self.values["activations"] = self.values.get("activations", 0) + 1
                                self.values["activation"] = event
                                self.values["terminal"] = event
                            elif kind == "ARCHIVED":
                                self.values["archives"] = self.values.get("archives", 0) + 1
                                self.values["terminal"] = event
                with self.path.open("rb") as handle:
                    handle.seek(max(0, self.offset - 128))
                    self.anchor = handle.read(min(128, self.offset))
                self.signature = signature
            except OSError:
                self.offset = 0
                self.signature = None
                self.values = {}
            return dict(self.values)


@lru_cache(maxsize=16)
def _lifecycle_projection(path: str) -> _LifecycleProjection:
    return _LifecycleProjection(path)
