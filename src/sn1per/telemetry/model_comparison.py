"""Bounded read-only ACTIVE versus CANDIDATE learning comparison."""

# Registry SQL-free parsing and compact read-model expressions stay readable.
# ruff: noqa: E501

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

COMPARISON_SCHEMA_VERSION = "model-comparison-v1"
_LIFECYCLE_TAIL_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class ModelComparisonSide:
    role: str
    model_id: str | None
    maturity: str | None
    feature_schema: str | None
    created_at: str | None
    trained_at: str | None
    training_status: str | None
    real_sample_count: int | None
    evaluation_domain: str | None
    metrics: dict[str, object]
    health: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "model_id": self.model_id,
            "maturity": self.maturity,
            "feature_schema": self.feature_schema,
            "created_at": self.created_at,
            "trained_at": self.trained_at,
            "training_status": self.training_status,
            "real_sample_count": self.real_sample_count,
            "evaluation_domain": self.evaluation_domain,
            "metrics": self.metrics,
            "health": self.health,
        }


@dataclass(frozen=True, slots=True)
class ModelComparisonResult:
    active_score: float | None
    candidate_score: float | None
    improvement: float | None
    promotion_threshold: float | None
    evaluation_domains_compatible: bool | None
    decision: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "active_score": self.active_score,
            "candidate_score": self.candidate_score,
            "improvement": self.improvement,
            "promotion_threshold": self.promotion_threshold,
            "evaluation_domains_compatible": self.evaluation_domains_compatible,
            "decision": self.decision,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ModelComparisonReadModel:
    active: ModelComparisonSide
    candidate: ModelComparisonSide
    comparison: ModelComparisonResult
    evaluated_at: str
    read_latency_ms: float
    lifecycle_records_read: int

    def to_dict(self) -> dict[str, object]:
        return {
            "comparison_schema_version": COMPARISON_SCHEMA_VERSION,
            "active": self.active.to_dict(),
            "candidate": self.candidate.to_dict(),
            "comparison": self.comparison.to_dict(),
            "evaluated_at": self.evaluated_at,
            "read_latency_ms": self.read_latency_ms,
            "lifecycle_records_read": self.lifecycle_records_read,
        }


def read_model_comparison(
    model_root: str | Path = "models",
    *,
    promotion_threshold: float | None = None,
    learning_status: str | None = None,
) -> ModelComparisonReadModel:
    """Read only ACTIVE/CANDIDATE metadata and bounded lifecycle telemetry."""
    started = perf_counter()
    root = Path(model_root)
    events = _tail_jsonl(root / "lifecycle.jsonl")
    active_path = _pointer(root / "ACTIVE")
    active_metadata = _metadata(active_path)
    registered = [item for item in events if item.get("event") == "REGISTERED"]
    candidate_event = registered[-1] if registered else None
    candidate_id = str(candidate_event.get("model_id")) if candidate_event else None
    candidate_path = root / f"sn1per_{candidate_id}" if candidate_id else None
    candidate_metadata = _metadata(candidate_path)
    terminal = _terminal_event(events, candidate_id)
    active = _side("ACTIVE", active_metadata, events, active_metadata.get("model_id"))
    candidate = _candidate_side(
        candidate_metadata, candidate_id, terminal, learning_status
    )
    result = _comparison_result(
        active_metadata,
        candidate_metadata,
        terminal,
        promotion_threshold,
        candidate_id,
    )
    return ModelComparisonReadModel(
        active=active,
        candidate=candidate,
        comparison=result,
        evaluated_at=datetime.now(timezone.utc).isoformat(),
        read_latency_ms=(perf_counter() - started) * 1000,
        lifecycle_records_read=len(events),
    )


def _side(
    role: str,
    metadata: dict[str, Any],
    events: list[dict[str, Any]],
    model_id: Any,
) -> ModelComparisonSide:
    model_id = str(model_id) if model_id else None
    metrics = _metrics(metadata)
    sample_count = _real_sample_count(metadata)
    return ModelComparisonSide(
        role=role,
        model_id=model_id,
        maturity=_string(metadata.get("maturity")),
        feature_schema=_string(metadata.get("feature_schema_version")),
        created_at=_string(metadata.get("created_at_utc")),
        trained_at=_string(metadata.get("trained_at_utc")),
        training_status=_lifecycle_status(events, model_id) if model_id else None,
        real_sample_count=sample_count,
        evaluation_domain=_evaluation_domain(metadata),
        metrics=metrics,
        health={"state": "UNAVAILABLE", "reason": "HEALTH_NOT_PERSISTED_FOR_MODEL"},
    )


def _candidate_side(
    metadata: dict[str, Any],
    candidate_id: str | None,
    terminal: dict[str, Any] | None,
    learning_status: str | None,
) -> ModelComparisonSide:
    side = _side("CANDIDATE", metadata, [], candidate_id)
    status = (
        "PROMOTED" if terminal and terminal.get("event") == "ACTIVATED"
        else "ARCHIVED" if terminal and terminal.get("event") == "ARCHIVED"
        else learning_status or "EVALUATING"
    ) if candidate_id else "NO CANDIDATE"
    return ModelComparisonSide(
        role=side.role,
        model_id=side.model_id,
        maturity=side.maturity,
        feature_schema=side.feature_schema,
        created_at=side.created_at,
        trained_at=side.trained_at,
        training_status=status,
        real_sample_count=side.real_sample_count,
        evaluation_domain=side.evaluation_domain,
        metrics=side.metrics,
        health=side.health,
    )


def _comparison_result(
    active: dict[str, Any],
    candidate: dict[str, Any],
    terminal: dict[str, Any] | None,
    threshold: float | None,
    candidate_id: str | None,
) -> ModelComparisonResult:
    if not candidate_id:
        return ModelComparisonResult(None, None, None, threshold, None, "UNAVAILABLE", "NO_CANDIDATE")
    if not active:
        return ModelComparisonResult(
            None, None, None, threshold, None, "UNAVAILABLE", "ACTIVE_MODEL_UNAVAILABLE"
        )
    active_domain = _evaluation_domain(active)
    candidate_domain = _evaluation_domain(candidate)
    compatible = bool(active_domain and candidate_domain and active_domain == candidate_domain)
    evaluation = terminal.get("evaluation", {}) if terminal else {}
    active_score = _number(evaluation.get("active_score"))
    candidate_score = _number(evaluation.get("candidate_score"))
    improvement = (
        candidate_score - active_score
        if active_score is not None and candidate_score is not None
        else _number(evaluation.get("net_improvement"))
    )
    if not compatible and active_domain != candidate_domain:
        return ModelComparisonResult(
            active_score, candidate_score, improvement, threshold, False,
            _lifecycle_decision(terminal), "EVALUATION_DOMAIN_MISMATCH",
        )
    return ModelComparisonResult(
        active_score, candidate_score, improvement, threshold, compatible,
        _lifecycle_decision(terminal),
        str(terminal.get("promotion_reason") or "CANDIDATE_COMPARISON_AVAILABLE")
        if terminal else "CANDIDATE_AWAITING_EVALUATION",
    )


def _lifecycle_decision(event: dict[str, Any] | None) -> str:
    if not event:
        return "RUNNING"
    return "PROMOTED" if event.get("event") == "ACTIVATED" else "ARCHIVED" if event.get("event") == "ARCHIVED" else "RUNNING"


def _metrics(metadata: dict[str, Any]) -> dict[str, object]:
    sides = metadata.get("models", {})
    if not isinstance(sides, dict):
        return {}
    values: dict[str, object] = {}
    for side in ("LONG", "SHORT"):
        metrics = sides.get(side, {}).get("metrics", {}) if isinstance(sides.get(side), dict) else {}
        test = metrics.get("test", metrics) if isinstance(metrics, dict) else {}
        values[side] = {
            name: test.get(name) for name in ("roc_auc", "pr_auc", "brier_score", "calibration")
            if isinstance(test, dict) and name in test
        }
    return values


def _evaluation_domain(metadata: dict[str, Any]) -> str | None:
    if not metadata:
        return None
    return "|".join(
        str(metadata.get(name))
        for name in ("feature_schema_version", "label_schema_version", "dataset_schema_version")
        if metadata.get(name) is not None
    ) or None


def _real_sample_count(metadata: dict[str, Any]) -> int | None:
    counts = metadata.get("origin_counts", {})
    if isinstance(counts, dict) and isinstance(counts.get("REAL"), dict):
        return sum(int(value) for value in counts["REAL"].values() if isinstance(value, (int, float)))
    return None


def _terminal_event(events: list[dict[str, Any]], model_id: str | None) -> dict[str, Any] | None:
    if not model_id:
        return None
    matches = [item for item in events if item.get("model_id") == model_id and item.get("event") in {"ACTIVATED", "ARCHIVED"}]
    return matches[-1] if matches else None


def _lifecycle_status(events: list[dict[str, Any]], model_id: str | None) -> str | None:
    terminal = _terminal_event(events, model_id)
    if terminal:
        return "PROMOTED" if terminal.get("event") == "ACTIVATED" else "ARCHIVED"
    return "ACTIVE"


def _pointer(path: Path) -> Path | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
        candidate = Path(value)
        return candidate if candidate.is_dir() else None
    except OSError:
        return None


def _metadata(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        value = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _tail_jsonl(path: Path, limit: int = 100) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            end = handle.tell()
            handle.seek(max(0, end - _LIFECYCLE_TAIL_BYTES))
            data = handle.read().decode("utf-8", errors="replace")
        lines = data.splitlines()[-limit:]
        return [record for line in lines if isinstance(record := _json(line), dict)]
    except OSError:
        return []


def _json(line: str) -> Any:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def _string(value: Any) -> str | None:
    return str(value) if value is not None else None


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None
