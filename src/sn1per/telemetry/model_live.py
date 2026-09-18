"""Bounded atomic telemetry source for the future Model Live View."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import Any

from ..domain import DecisionSide, ExplanationSnapshot, LiveDecisionCycle
from ..status import _pid_is_alive

_LOGGER = logging.getLogger(__name__)

MODEL_LIVE_SCHEMA_VERSION = "model-live-v1"
DEFAULT_HISTORY_LIMIT = 50
MAX_HISTORY_LIMIT = 500
STALE_AFTER_SECONDS = 10.0
OFFLINE_AFTER_SECONDS = 30.0


class TelemetryLiveness(StrEnum):
    ONLINE = "ONLINE"
    STALE = "STALE"
    OFFLINE = "OFFLINE"


@dataclass(frozen=True, slots=True)
class ModelLiveHistoryEntry:
    timestamp_utc: datetime
    prediction_id: str
    p_long: float
    p_short: float
    directional_edge: float
    decision: str
    regime: str | float | None
    semantic_states: dict[str, str]
    top_drivers: dict[str, tuple[dict[str, object], ...]]
    execution_marker: dict[str, object] | None = None
    snapshot: ExplanationSnapshot | None = None
    cycle: LiveDecisionCycle | None = None

    @classmethod
    def from_snapshot(
        cls,
        snapshot: ExplanationSnapshot,
        execution_marker: dict[str, object] | None = None,
    ) -> "ModelLiveHistoryEntry":
        def drivers(side: str) -> tuple[dict[str, object], ...]:
            channel = snapshot.long_explanation if side == "LONG" else snapshot.short_explanation
            if channel is None:
                return ()
            return tuple(
                item.to_dict()
                for item in (*channel.top_positive_drivers, *channel.top_negative_drivers)
            )

        return cls(
            snapshot.timestamp_utc,
            snapshot.prediction_id,
            snapshot.p_long,
            snapshot.p_short,
            snapshot.directional_edge,
            snapshot.final_decision.value,
            snapshot.market_context.get("regime"),
            {signal.name: signal.state.value for signal in snapshot.semantic_signals},
            {"LONG": drivers("LONG"), "SHORT": drivers("SHORT")},
            dict(execution_marker) if execution_marker is not None else None,
            snapshot,
        )

    @classmethod
    def from_cycle(cls, cycle: LiveDecisionCycle) -> "ModelLiveHistoryEntry":
        if cycle.explanation is None:
            return cls(
                cycle.prediction_timestamp_utc,
                cycle.prediction_id,
                cycle.p_long,
                cycle.p_short,
                cycle.directional_edge,
                cycle.final_action,
                None,
                {},
                {},
                cycle=cycle,
            )
        entry = cls.from_snapshot(cycle.explanation)
        return cls(
            entry.timestamp_utc,
            entry.prediction_id,
            entry.p_long,
            entry.p_short,
            entry.directional_edge,
            cycle.final_action,
            entry.regime,
            entry.semantic_states,
            entry.top_drivers,
            {
                "cycle_id": cycle.cycle_id,
                "cycle_sequence": cycle.cycle_sequence,
                "model_signal": cycle.model_signal.value,
                "final_action": cycle.final_action,
                "execution_attempted": cycle.execution_attempted,
                "execution_status": cycle.execution_status,
                "block_reason": cycle.block_reason,
                "order_id": cycle.order_id,
                "deal_id": cycle.deal_id,
            },
            cycle.explanation,
            cycle,
        )

    def to_dict(self) -> dict[str, object]:
        cycle = (
            dict(self.cycle.to_dict(include_explanation=False)) if self.cycle is not None else None
        )
        # The snapshot is already stored beside the cycle in a history entry.
        # Keep the persisted record bounded while retaining lossless typed reads.
        if cycle is not None:
            cycle.pop("explanation", None)
        return {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "prediction_id": self.prediction_id,
            "p_long": self.p_long,
            "p_short": self.p_short,
            "directional_edge": self.directional_edge,
            "decision": self.decision,
            "regime": self.regime,
            "semantic_states": dict(sorted(self.semantic_states.items())),
            "top_drivers": {side: list(items) for side, items in sorted(self.top_drivers.items())},
            "execution_marker": self.execution_marker,
            "snapshot": self.snapshot.to_dict() if self.snapshot is not None else None,
            "cycle": cycle,
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, include_details: bool = True
    ) -> "ModelLiveHistoryEntry":
        if any(
            not isinstance(data.get(key), (int, float))
            or not math.isfinite(data[key])
            or not 0 <= data[key] <= 1
            for key in ("p_long", "p_short")
        ):
            raise ValueError("history probabilities are unavailable")
        raw_drivers = data.get("top_drivers", {})
        drivers = raw_drivers if isinstance(raw_drivers, dict) else {}
        raw_snapshot = data.get("snapshot") if include_details else None
        snapshot = None
        if isinstance(raw_snapshot, dict):
            try:
                snapshot = ExplanationSnapshot.from_dict(raw_snapshot)
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                snapshot = None
        if snapshot is not None and (
            snapshot.prediction_id != data.get("prediction_id")
            or snapshot.p_long != data.get("p_long")
            or snapshot.p_short != data.get("p_short")
        ):
            snapshot = None
        # Cycle identity must survive summary -> detailed inspection transitions.
        raw_cycle = data.get("cycle")
        cycle = None
        if isinstance(raw_cycle, dict):
            try:
                cycle_data = dict(raw_cycle)
                if not include_details:
                    cycle_data.pop("explanation", None)
                if "explanation" not in cycle_data and snapshot is not None:
                    cycle_data["explanation"] = snapshot.to_dict()
                cycle = LiveDecisionCycle.from_dict(cycle_data)
                snapshot = cycle.explanation
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                cycle = None
                snapshot = None
        return cls(
            _timestamp(data.get("timestamp_utc")),
            str(data.get("prediction_id", "")),
            _float(data.get("p_long"), 0.0),
            _float(data.get("p_short"), 0.0),
            _float(
                data.get("directional_edge"),
                _float(data.get("p_long"), 0.0) - _float(data.get("p_short"), 0.0),
            ),
            str(data.get("decision", data.get("side", "NONE"))),
            data.get("regime"),
            {
                str(key): str(value)
                for key, value in (data.get("semantic_states", {}) or {}).items()
            },
            {
                str(side): tuple(item for item in values if isinstance(item, dict))
                for side, values in drivers.items()
                if isinstance(values, list)
            },
            (
                data.get("execution_marker")
                if isinstance(data.get("execution_marker"), dict)
                else None
            ),
            snapshot,
            cycle,
        )


@dataclass(frozen=True, slots=True)
class TelemetryProbability:
    timestamp_utc: datetime
    prediction_id: str
    p_long: float
    p_short: float
    directional_edge: float


@dataclass(frozen=True, slots=True)
class TelemetryDecision:
    timestamp_utc: datetime
    prediction_id: str
    decision: str


@dataclass(frozen=True, slots=True)
class ModelLiveTelemetry:
    runtime_status: TelemetryLiveness
    last_updated_utc: datetime | None
    telemetry_age_seconds: float | None
    current_snapshot: ExplanationSnapshot | None
    recent_history: tuple[ModelLiveHistoryEntry, ...]
    recent_state_changes: tuple[dict[str, object], ...]
    model_metadata: dict[str, object]
    health_context: dict[str, object]
    current_is_historical: bool
    history_limit: int = DEFAULT_HISTORY_LIMIT
    current_cycle: LiveDecisionCycle | None = None

    @property
    def recent_probability_history(self) -> tuple[TelemetryProbability, ...]:
        return tuple(
            TelemetryProbability(
                item.timestamp_utc,
                item.prediction_id,
                item.p_long,
                item.p_short,
                item.directional_edge,
            )
            for item in self.recent_history
        )

    @property
    def recent_decisions(self) -> tuple[TelemetryDecision, ...]:
        return tuple(
            TelemetryDecision(item.timestamp_utc, item.prediction_id, item.decision)
            for item in self.recent_history
        )


class ModelLiveReader:
    """Typed read-only access to one compact atomic telemetry file."""

    def __init__(
        self,
        path: str | Path,
        *,
        stale_after_seconds: float = STALE_AFTER_SECONDS,
        offline_after_seconds: float = OFFLINE_AFTER_SECONDS,
    ) -> None:
        self.path = Path(path)
        self.stale_after_seconds = stale_after_seconds
        self.offline_after_seconds = offline_after_seconds

    def read(
        self, *, now: datetime | None = None, include_history: bool | str = True
    ) -> ModelLiveTelemetry:
        payload = _read_payload(self.path)
        current_time = now or datetime.now(timezone.utc)
        if not payload:
            return _empty_telemetry(self.path)
        updated = _optional_timestamp(payload.get("last_updated_utc"))
        age = max(0.0, (current_time - updated).total_seconds()) if updated is not None else None
        persisted_status = str(payload.get("runtime_status", TelemetryLiveness.OFFLINE.value))
        status = _liveness(
            persisted_status, age, self.stale_after_seconds, self.offline_after_seconds
        )
        current = payload.get("current_snapshot")
        try:
            explanation = (
                ExplanationSnapshot.from_dict(current) if isinstance(current, dict) else None
            )
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            explanation = None
        current_cycle = None
        if isinstance(payload.get("current_cycle"), dict):
            try:
                current_cycle = LiveDecisionCycle.from_dict(payload["current_cycle"])
                explanation = current_cycle.explanation
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                current_cycle = None
        if explanation is not None and (
            not all(
                math.isfinite(value)
                for value in (explanation.p_long, explanation.p_short, explanation.directional_edge)
            )
            or not 0 <= explanation.p_long <= 1
            or not 0 <= explanation.p_short <= 1
        ):
            explanation = None
            current_cycle = None
        if current_cycle is not None and explanation is None:
            explanation = ExplanationSnapshot(
                current_cycle.prediction_timestamp_utc,
                current_cycle.prediction_id,
                current_cycle.model_id,
                current_cycle.feature_schema,
                current_cycle.p_long,
                current_cycle.p_short,
                current_cycle.directional_edge,
                current_cycle.model_signal,
                (),
                {"explanation_state": "PENDING"},
                model_maturity=current_cycle.model_maturity,
            )
        history = payload.get("recent_history", ()) if include_history else ()
        if not isinstance(history, list):
            history = []
        if include_history is True and payload.get("history_storage") == "companion-v1":
            detail_payload = _read_payload(_history_path(self.path))
            detail_rows = detail_payload.get("recent_history")
            details = {
                _entry_key(item): item
                for item in (detail_rows if isinstance(detail_rows, list) else [])[
                    -MAX_HISTORY_LIMIT:
                ]
                if isinstance(item, dict)
            }
            current_raw = payload.get("current_cycle")
            current_raw = current_raw if isinstance(current_raw, dict) else {}
            if current_raw.get("explanation"):
                details[current_raw.get("cycle_id")] = {
                    "timestamp_utc": current_raw.get("prediction_timestamp_utc"),
                    "prediction_id": current_raw.get("prediction_id"),
                    "p_long": current_raw.get("p_long"),
                    "p_short": current_raw.get("p_short"),
                    "directional_edge": current_raw.get("directional_edge"),
                    "decision": current_raw.get("final_action"),
                    "snapshot": current_raw.get("explanation"),
                    "cycle": current_raw,
                }
            history = [
                _merge_history_detail(item, details) for item in history[-MAX_HISTORY_LIMIT:]
            ]

        include_history_details = include_history is True
        entries_list = []
        if isinstance(history, list):
            for item in history[-MAX_HISTORY_LIMIT:]:
                if not isinstance(item, dict):
                    continue
                try:
                    entries_list.append(
                        ModelLiveHistoryEntry.from_dict(
                            item, include_details=include_history_details
                        )
                    )
                except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                    continue
        entries = tuple(entries_list)
        state_changes = payload.get("recent_state_changes", ()) if include_history else ()
        return ModelLiveTelemetry(
            status,
            updated,
            age,
            explanation,
            entries,
            tuple(item for item in state_changes[-MAX_HISTORY_LIMIT:] if isinstance(item, dict))
            if isinstance(state_changes, list)
            else (),
            dict(payload.get("model_metadata", {}))
            if isinstance(payload.get("model_metadata"), dict)
            else {},
            dict(payload.get("health_context", {}))
            if isinstance(payload.get("health_context"), dict)
            else {},
            status is not TelemetryLiveness.ONLINE,
            max(
                1,
                min(MAX_HISTORY_LIMIT, _history_limit(payload.get("history_limit"))),
            ),
            current_cycle,
        )


class ModelLiveReadModel:
    """Incremental bounded publisher with a coalescing atomic-write worker."""

    def __init__(self, path: str | Path, *, history_limit: int = DEFAULT_HISTORY_LIMIT) -> None:
        if not 1 <= history_limit <= MAX_HISTORY_LIMIT:
            raise ValueError(f"history_limit must be between 1 and {MAX_HISTORY_LIMIT}")
        self.path = Path(path)
        self.history_limit = history_limit
        existing = ModelLiveReader(self.path).read()
        self._current = existing.current_snapshot
        self._current_cycle = existing.current_cycle
        self._cycle_sequence = max(
            ([existing.current_cycle.cycle_sequence] if existing.current_cycle is not None else [])
            + [
                item.cycle.cycle_sequence
                for item in existing.recent_history
                if item.cycle is not None
            ],
            default=0,
        )
        self._history: deque[ModelLiveHistoryEntry] = deque(
            existing.recent_history, maxlen=history_limit
        )
        self._encoded_entries: dict[int, tuple[ModelLiveHistoryEntry, dict]] = {}
        self._last_history_write_ns = 0
        self._force_history = False
        self._state_changes: deque[dict[str, object]] = deque(
            existing.recent_state_changes, maxlen=history_limit
        )
        self._model_metadata = dict(existing.model_metadata)
        self._health_context = dict(existing.health_context)
        self._last_updated_utc = existing.last_updated_utc
        self._runtime_status = TelemetryLiveness.OFFLINE
        self._lock = Lock()
        self._condition = Condition(self._lock)
        self._pending: dict[str, object] | None = None
        self._writing = False
        self._closed = False
        self._worker = Thread(
            target=self._write_loop, name="sn1per-model-live-telemetry", daemon=True
        )
        self._worker.start()

    def update(
        self,
        snapshot: ExplanationSnapshot,
        *,
        execution_marker: dict[str, object] | None = None,
    ) -> None:
        with self._condition:
            sequence = self._cycle_sequence + 1
        cycle = LiveDecisionCycle(
            sequence,
            f"cycle-{sequence:012d}",
            snapshot.prediction_id,
            snapshot.timestamp_utc,
            snapshot.timestamp_utc,
            snapshot.p_long,
            snapshot.p_short,
            snapshot.directional_edge,
            snapshot,
            snapshot.final_decision,
            snapshot.final_decision.value,
            snapshot.final_decision is not DecisionSide.NONE,
        )
        if execution_marker:
            cycle = _cycle_with_marker(cycle, execution_marker)
        self.update_cycle(cycle)

    def update_cycle(self, cycle: LiveDecisionCycle) -> None:
        """Publish a complete cycle; stale callbacks are ignored."""
        with self._condition:
            if cycle.cycle_sequence <= self._cycle_sequence:
                return
            self._cycle_sequence = cycle.cycle_sequence
            entry = ModelLiveHistoryEntry.from_cycle(cycle)
            previous = self._history[-1] if self._history else None
            self._current_cycle = cycle
            self._current = cycle.explanation
            self._history.append(entry)
            self._append_state_changes(previous, entry)
            self._last_updated_utc = datetime.now(timezone.utc)
            self._runtime_status = TelemetryLiveness.ONLINE
            self._model_metadata = {
                "model_id": cycle.model_id,
                "model_version": cycle.explanation.model_version if cycle.explanation else None,
                "maturity": cycle.model_maturity,
                "feature_schema": cycle.feature_schema,
            }
            self._health_context = {
                "long_explanation_available": cycle.explanation is not None
                and cycle.explanation.long_explanation is not None,
                "short_explanation_available": cycle.explanation is not None
                and cycle.explanation.short_explanation is not None,
                "schema_compatible": True,
                "history_size": len(self._history),
            }
            self._queue_write_locked()

    def enrich_cycle(self, cycle: LiveDecisionCycle, explanation: ExplanationSnapshot) -> None:
        """Attach optional detail only to its original core; never regress current state."""
        enriched = replace(cycle, explanation=explanation)
        with self._condition:
            for index, item in enumerate(self._history):
                if item.cycle and item.cycle.cycle_id == cycle.cycle_id:
                    if item.cycle.to_dict(include_explanation=False) != cycle.to_dict(
                        include_explanation=False
                    ):
                        return
                    entry = ModelLiveHistoryEntry.from_cycle(enriched)
                    previous = next(
                        (
                            item
                            for item in reversed(tuple(self._history)[:index])
                            if item.semantic_states
                        ),
                        None,
                    )
                    self._append_state_changes(previous, entry)
                    self._history[index] = entry
                    if self._current_cycle and self._current_cycle.cycle_id == cycle.cycle_id:
                        self._current_cycle = enriched
                        self._current = explanation
                        self._health_context = self._health_context | {
                            "long_explanation_available": explanation.long_explanation is not None,
                            "short_explanation_available": explanation.short_explanation
                            is not None,
                        }
                    self._queue_write_locked()
                    return

    @property
    def last_cycle_sequence(self) -> int:
        with self._condition:
            return self._cycle_sequence

    def mark_offline(self) -> None:
        with self._condition:
            self._runtime_status = TelemetryLiveness.OFFLINE
            self._queue_write_locked()
        self.flush()

    def flush(self) -> None:
        with self._condition:
            self._force_history = True
            self._queue_write_locked()
            while self._pending is not None or self._writing:
                self._condition.wait(timeout=1.0)

    def close(self) -> None:
        if self._closed:
            return
        self.mark_offline()
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._worker.join(timeout=2.0)

    def _append_state_changes(
        self,
        previous: ModelLiveHistoryEntry | None,
        current: ModelLiveHistoryEntry,
    ) -> None:
        previous_states = previous.semantic_states if previous else {}
        for name, state in sorted(current.semantic_states.items()):
            old_state = previous_states.get(name)
            if old_state is not None and old_state != state:
                self._state_changes.append(
                    {
                        "timestamp_utc": current.timestamp_utc.isoformat(),
                        "signal": name,
                        "previous_state": old_state,
                        "state": state,
                    }
                )

    def _queue_write_locked(self) -> None:
        self._pending = self._payload_locked()
        self._condition.notify_all()

    def _payload_locked(self) -> dict[str, object]:
        return {
            "schema_version": MODEL_LIVE_SCHEMA_VERSION,
            "publication_epoch_ns": time.time_ns(),
            "runtime_status": self._runtime_status.value,
            "last_updated_utc": (
                self._last_updated_utc.isoformat() if self._last_updated_utc else None
            ),
            "history_limit": self.history_limit,
            "current_snapshot": self._current,
            "current_cycle": self._current_cycle,
            "recent_history": tuple(self._history),
            "recent_state_changes": list(self._state_changes),
            "model_metadata": dict(sorted(self._model_metadata.items())),
            "health_context": dict(sorted(self._health_context.items())),
        }

    def _write_loop(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._pending is None and self._closed:
                    return
                frame = self._pending
                force_history = self._force_history
                self._force_history = False
                self._pending = None
                self._writing = True
            try:
                payload, details = self._serialize_frame(frame)
                self._write_payload(payload)
                if force_history or time.perf_counter_ns() - self._last_history_write_ns >= 1e9:
                    self._write_payload(details, path=_history_path(self.path))
                    self._last_history_write_ns = time.perf_counter_ns()
            except Exception:
                _LOGGER.exception("optional Model Live serialization failed")
            finally:
                with self._condition:
                    self._writing = False
                    self._condition.notify_all()

    def _serialize_frame(self, frame: dict[str, object]) -> tuple[dict, dict]:
        entries = frame["recent_history"]
        encoded = {}
        for entry in entries:
            cached = self._encoded_entries.get(id(entry))
            encoded[id(entry)] = (
                cached if cached and cached[0] is entry else (entry, entry.to_dict())
            )
        self._encoded_entries = encoded
        full_history = [encoded[id(entry)][1] for entry in entries]
        cycle = frame["current_cycle"]
        payload = frame | {
            "current_cycle": cycle.to_dict() if cycle else None,
            "current_snapshot": None
            if cycle
            else (frame["current_snapshot"].to_dict() if frame["current_snapshot"] else None),
            "history_storage": "companion-v1",
            "recent_history": [
                {k: v for k, v in item.items() if k != "snapshot"} for item in full_history
            ],
        }
        details = {
            "schema_version": "model-live-history-v1",
            "publication_epoch_ns": frame["publication_epoch_ns"],
            "current_cycle": {"cycle_sequence": cycle.cycle_sequence if cycle else 0},
            "recent_history": full_history,
        }
        return payload, details

    def _write_payload(self, payload: dict[str, object], *, path: Path | None = None) -> None:
        """Keep transient Windows file locks from terminating the writer."""
        delay = 0.02
        for attempt in range(4):
            try:
                _atomic_write(path or self.path, payload)
                return
            except OSError as exc:
                if attempt == 3:
                    _LOGGER.exception("Model Live telemetry write failed", exc_info=exc)
                    return
                time.sleep(delay)
                delay *= 2


def read_model_live(
    path: str | Path,
    *,
    now: datetime | None = None,
    include_history: bool | str = True,
) -> ModelLiveTelemetry:
    return ModelLiveReader(path).read(now=now, include_history=include_history)


def _empty_telemetry(path: Path) -> ModelLiveTelemetry:
    del path
    return ModelLiveTelemetry(TelemetryLiveness.OFFLINE, None, None, None, (), (), {}, {}, True)


def _cycle_with_marker(cycle: LiveDecisionCycle, marker: dict[str, object]) -> LiveDecisionCycle:
    """Preserve legacy marker updates while keeping the cycle typed."""
    status = marker.get("submission_result") or marker.get("status")
    return LiveDecisionCycle(
        cycle.cycle_sequence,
        cycle.cycle_id,
        cycle.prediction_id,
        cycle.market_event_timestamp_utc,
        cycle.prediction_timestamp_utc,
        cycle.p_long,
        cycle.p_short,
        cycle.directional_edge,
        cycle.explanation,
        cycle.model_signal,
        cycle.final_action,
        cycle.strategy_eligible,
        cycle.threshold_evidence,
        cycle.lifecycle_state,
        cycle.block_reason,
        bool(marker.get("submission_attempted", marker.get("execution_attempted", False))),
        str(status) if status is not None else cycle.execution_status,
        str(marker.get("reason")) if marker.get("reason") is not None else cycle.execution_reason,
        _optional_int(marker.get("submission_retcode") or marker.get("retcode"))
        or cycle.execution_retcode,
        _optional_int(marker.get("order_id")) or cycle.order_id,
        _optional_int(marker.get("deal_id")) or cycle.deal_id,
        cycle.execution_timestamp_utc,
        _optional_timestamp(
            marker.get("submission_timestamp_utc")
            or marker.get("accepted_submission_timestamp_utc")
        )
        or cycle.submission_timestamp_utc,
        model_id=cycle.model_id,
        feature_schema=cycle.feature_schema,
        model_maturity=cycle.model_maturity,
        decision_timestamp_utc=cycle.decision_timestamp_utc,
        cooldown_started_utc=cycle.cooldown_started_utc,
        cooldown_duration_ms=cycle.cooldown_duration_ms,
        cooldown_remaining_ms=cycle.cooldown_remaining_ms,
        execution_state=cycle.execution_state,
        execution_id=cycle.execution_id,
        execution_mode=cycle.execution_mode,
    )


def _merge_history_detail(item: Any, details: dict) -> Any:
    """Optional companion data can enrich only the exact authoritative core."""
    if not isinstance(item, dict):
        return item
    detail = details.get(_entry_key(item))
    if not isinstance(detail, dict):
        return item
    core, candidate = item.get("cycle"), detail.get("cycle")
    if isinstance(core, dict) and isinstance(candidate, dict):
        if {k: v for k, v in core.items() if k != "explanation"} != {
            k: v for k, v in candidate.items() if k != "explanation"
        }:
            return item
    elif core != candidate:
        return item
    if any(
        item.get(key) != detail.get(key)
        for key in ("prediction_id", "p_long", "p_short", "directional_edge", "decision")
    ):
        return item
    return detail


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _liveness(
    status: str, age: float | None, stale_after: float, offline_after: float
) -> TelemetryLiveness:
    if status != TelemetryLiveness.ONLINE.value or age is None or age > offline_after:
        return TelemetryLiveness.OFFLINE
    return TelemetryLiveness.STALE if age > stale_after else TelemetryLiveness.ONLINE


def _history_path(path: Path) -> Path:
    return path.with_name(path.stem + ".history" + path.suffix)


def _entry_key(item: dict) -> str:
    cycle = item.get("cycle")
    return str(cycle.get("cycle_id")) if isinstance(cycle, dict) else str(item.get("prediction_id"))


def _read_payload(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _atomic_write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    lock_fd: int | None = None
    for _ in range(200):
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(lock_fd, str(os.getpid()).encode("ascii"))
            break
        except FileExistsError:
            _remove_dead_lock(lock_path)
            time.sleep(0.01)
    if lock_fd is None:
        raise PermissionError(f"telemetry write lock is busy: {lock_path}")
    temporary: Path | None = None
    try:
        existing = _read_payload(path)
        if (_cycle_sequence(existing), _publication_order(existing)) > (
            _cycle_sequence(payload),
            _publication_order(payload),
        ):
            return
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(
                json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        os.close(lock_fd)
        lock_path.unlink(missing_ok=True)


def _publication_order(payload: dict[str, object]) -> int:
    try:
        return int(payload.get("publication_epoch_ns", 0))
    except (TypeError, ValueError):
        return 0


def _cycle_sequence(payload: dict[str, object]) -> int:
    current = payload.get("current_cycle")
    if not isinstance(current, dict):
        return 0
    try:
        return int(current.get("cycle_sequence", 0))
    except (TypeError, ValueError):
        return 0


def _remove_dead_lock(lock_path: Path) -> None:
    """Recover a lock left by a terminated writer without stealing live locks."""
    try:
        if time.time() - lock_path.stat().st_mtime < 10.0:
            return
        raw_pid = lock_path.read_text(encoding="ascii").strip()
        try:
            alive = bool(raw_pid) and _pid_is_alive(int(raw_pid))
        except ValueError:
            alive = False
        if not alive:
            lock_path.unlink(missing_ok=True)
    except OSError:
        return


def _timestamp(value: Any) -> datetime:
    parsed = _optional_timestamp(value)
    return parsed or datetime.fromtimestamp(0, timezone.utc)


def _optional_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _history_limit(value: Any) -> int:
    try:
        return max(1, min(MAX_HISTORY_LIMIT, int(value)))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_HISTORY_LIMIT
