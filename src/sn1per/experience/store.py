"""Append-only local experience records for live and offline learning."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import local
from time import perf_counter
from typing import Any, Iterable

from ..domain import Decision, ExplanationSnapshot, FeatureSnapshot, MarketEvent, Prediction
from ..features import FeatureEngine
from ..features.schema import FEATURE_SCHEMA_VERSION, feature_schema
from ..labels.contracts import (
    LABEL_SCHEMA_VERSION,
    LabelOutcome,
    LabelSide,
    OpportunityLabel,
)
from ..labels.labeler import OfflineLabeler, _barrier_price, _valid

EXPERIENCE_SCHEMA_VERSION = "experience-v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_ORIGINS = {"REAL", "HISTORICAL", "SYNTHETIC"}
_LOGGER = logging.getLogger("sn1per.experience")
_SCAN_METRICS: list[dict[str, Any]] = []
_WARNED_MALFORMED: set[tuple[str, int, str]] = set()
_READ_CACHE: dict[str, tuple[int, int, tuple[dict[str, Any], ...]]] = {}


class ExperienceError(ValueError):
    """Raised when experience cannot be safely recorded or matured."""


@dataclass(frozen=True, slots=True)
class MaturedExperience:
    session_id: str
    labels: tuple[OpportunityLabel, ...]
    label_count: int


def scan_metrics_count() -> int:
    """Return the process-local number of completed JSONL scans."""
    return len(_SCAN_METRICS)


def scan_metrics_since(start: int) -> tuple[dict[str, Any], ...]:
    """Return completed JSONL scan metrics after a process-local checkpoint."""
    return tuple(_SCAN_METRICS[start:])


def clear_read_cache() -> None:
    """Release startup scan records before normal LIVE processing continues."""
    _READ_CACHE.clear()


def _utc(value: datetime) -> str:
    if value.tzinfo is None:
        raise ExperienceError("experience timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat()


def _label_payload(label: OpportunityLabel) -> dict[str, Any]:
    return {
        "label_schema_version": label.label_schema_version,
        "timestamp_utc": _utc(label.timestamp_utc),
        "side": label.side.value,
        "entry_price": label.entry_price,
        "target_price": label.target_price,
        "stop_price": label.stop_price,
        "outcome": label.outcome.value,
        "outcome_timestamp_utc": (
            _utc(label.outcome_timestamp_utc) if label.outcome_timestamp_utc else None
        ),
        "time_to_outcome_seconds": label.time_to_outcome_seconds,
        "source_sequence": label.source_sequence,
        "symbol_context": label.symbol_context,
        "session_id": label.session_id,
    }


class ExperienceStore:
    """Append-only JSONL store that never persists account or terminal details."""

    def __init__(
        self, root: str | Path, *, session_id: str, origin: str, load_existing: bool = True
    ) -> None:
        if not _SAFE_ID.fullmatch(session_id):
            raise ExperienceError("session_id contains unsupported path characters")
        if origin not in _ORIGINS:
            raise ExperienceError("origin must be REAL, HISTORICAL, or SYNTHETIC")
        self.root = Path(root) / "experience"
        self.session_id = session_id
        self.origin = origin
        self._load_existing = load_existing
        self._append_local = local()
        self._streaming_labels = False
        self._live_candidate_cursor = -1
        self._live_pending_candidates: set[int] = set()
        labels = self.read_records("labels") if load_existing else ()
        self._label_outcomes: dict[tuple[str, str], str] = {}
        self._matured: set[tuple[str, str]] = {
            key
            for record in labels
            if record.get("session_id") == self.session_id
            for key in [(str(record.get("timestamp_utc")), str(record.get("side")))]
            if record.get("outcome") != LabelOutcome.UNRESOLVED.value
        }
        for record in labels:
            if record.get("session_id") == self.session_id:
                self._label_outcomes[
                    (str(record.get("timestamp_utc")), str(record.get("side")))
                ] = str(record.get("outcome"))

    def _append(self, stream: str, payload: dict[str, Any]) -> None:
        record = {
            "experience_schema_version": EXPERIENCE_SCHEMA_VERSION,
            "session_id": self.session_id,
            "origin": self.origin,
            **payload,
        }
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        buffers = getattr(self._append_local, "buffers", None)
        if buffers is not None:
            buffers.setdefault(stream, []).append(encoded)
            self._append_local.buffer_bytes += len(encoded)
            if self._append_local.buffer_bytes >= 1024 * 1024:
                self._flush_appends()
            return
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{stream}.jsonl"
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

    @contextmanager
    def durable_batch(self):
        """Group a bounded worker batch into one durable append per stream.

        Buffers are thread-local. A synchronous caller retains immediate durability.
        SQL label projections flush their evidence before committing their checkpoint.
        """
        if getattr(self._append_local, "buffers", None) is not None:
            yield
            return
        self._append_local.buffers = {}
        self._append_local.buffer_bytes = 0
        try:
            yield
        finally:
            try:
                self._flush_appends()
            finally:
                self._append_local.buffers = None

    def _flush_appends(self) -> None:
        buffers = getattr(self._append_local, "buffers", None)
        if not buffers:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        for stream, lines in buffers.items():
            with (self.root / f"{stream}.jsonl").open(
                "a", encoding="utf-8", newline="\n"
            ) as handle:
                handle.writelines(lines)
                handle.flush()
                os.fsync(handle.fileno())
        buffers.clear()
        self._append_local.buffer_bytes = 0

    @classmethod
    def discover(
        cls, root: str | Path, *, load_existing: bool = True
    ) -> tuple["ExperienceStore", ...]:
        """Discover persisted sessions without conflating their origins."""
        base = Path(root) / "experience"
        if not base.exists():
            return ()
        sessions: dict[str, str] = {}
        for stream in ("market_events", "opportunities", "labels"):
            path = base / f"{stream}.jsonl"
            if not path.exists():
                continue
            for record in _read_jsonl(path, caller="ExperienceStore.discover"):
                session_id = record.get("session_id")
                origin = record.get("origin")
                if isinstance(session_id, str) and origin in _ORIGINS:
                    sessions.setdefault(session_id, origin)
        return tuple(
            cls(root, session_id=session_id, origin=origin, load_existing=load_existing)
            for session_id, origin in sorted(sessions.items())
        )

    def record_market_event(self, event: MarketEvent) -> None:
        self._append(
            "market_events",
            {
                "timestamp_utc": _utc(event.timestamp_utc),
                "symbol": event.symbol_context,
                "bid": event.bid,
                "ask": event.ask,
                "last": event.last,
                "volume": event.volume,
                "flags": sorted(event.flags),
                "source_sequence": event.source_sequence,
                "symbol_context": event.symbol_context,
                "session_open_utc": (
                    _utc(event.session_open_utc) if event.session_open_utc else None
                ),
                "session_close_utc": (
                    _utc(event.session_close_utc) if event.session_close_utc else None
                ),
                "session_id_context": event.session_id,
                "session_source": event.session_source,
                "session_provenance": event.session_provenance,
                "session_quality_flags": sorted(event.session_quality_flags),
                "broker_session_open_utc": (
                    _utc(event.broker_session_open_utc) if event.broker_session_open_utc else None
                ),
                "broker_session_close_utc": (
                    _utc(event.broker_session_close_utc) if event.broker_session_close_utc else None
                ),
                "broker_session_id": event.broker_session_id,
                "broker_session_source": event.broker_session_source,
                "broker_session_provenance": event.broker_session_provenance,
                "market_session_open_utc": (
                    _utc(event.market_session_open_utc) if event.market_session_open_utc else None
                ),
                "market_session_close_utc": (
                    _utc(event.market_session_close_utc) if event.market_session_close_utc else None
                ),
                "market_session_id": event.market_session_id,
                "market_session_source": event.market_session_source,
                "market_session_provenance": event.market_session_provenance,
            },
        )

    def record_prediction(self, prediction: Prediction, *, cycle_id: str | None = None) -> None:
        provenance = _prediction_provenance(prediction, cycle_id=cycle_id)
        self._append(
            "predictions",
            {
                "timestamp_utc": _utc(prediction.timestamp_utc),
                "model_id": prediction.model_id,
                "prediction_id": prediction.prediction_id,
                "p_long": prediction.p_long,
                "p_short": prediction.p_short,
                "feature_schema_version": prediction.feature_schema_version,
                **provenance,
            },
        )

    def record_explanation_snapshot(self, explanation: ExplanationSnapshot) -> None:
        """Append a self-contained explanation without changing legacy streams."""
        self._append("explanations", explanation.to_dict())

    def record_decision(
        self,
        decision: Decision,
        *,
        model_id: str,
        lifecycle: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "timestamp_utc": _utc(decision.timestamp_utc),
            "model_id": model_id,
            "side": decision.side.value,
            "confidence": decision.confidence,
            "reason_codes": list(decision.reason_codes),
        }
        if lifecycle is not None:
            payload["lifecycle"] = lifecycle
        if provenance is not None:
            payload.update(provenance)
        self._append(
            "decisions",
            payload,
        )

    def record_opportunity(
        self,
        snapshot: FeatureSnapshot,
        prediction: Prediction,
        decision: Decision,
        *,
        lifecycle: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "timestamp_utc": _utc(snapshot.timestamp_utc),
            "model_id": prediction.model_id,
            "prediction_id": prediction.prediction_id,
            "feature_schema_version": snapshot.feature_schema_version,
            "features": snapshot.numeric_features,
            "decision_side": decision.side.value,
            "confidence": decision.confidence,
            "reason_codes": list(decision.reason_codes),
        }
        if lifecycle is not None:
            payload["lifecycle"] = lifecycle
        if provenance is not None:
            payload.update(provenance)
        self._append(
            "opportunities",
            payload,
        )

    def record_feature_snapshot(self, snapshot: FeatureSnapshot) -> None:
        """Persist every causal snapshot produced during REAL accumulation."""
        self._append(
            "feature_snapshots",
            {
                "timestamp_utc": _utc(snapshot.timestamp_utc),
                "feature_schema_version": snapshot.feature_schema_version,
                "features": snapshot.numeric_features,
                "context_features": snapshot.context_features,
                "quality_flags": sorted(snapshot.quality_flags),
            },
        )

    def record_session_metadata(self, metadata: dict[str, Any]) -> None:
        """Append an externally sourced session observation for coverage diagnostics."""
        self._append("session_metadata", metadata)

    def record_lifecycle(self, lifecycle: dict[str, Any]) -> None:
        self._append("lifecycle", lifecycle)

    def record_execution(
        self,
        result: Any,
        *,
        lifecycle: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        values = asdict(result) if hasattr(result, "__dataclass_fields__") else dict(result)
        for key, value in tuple(values.items()):
            if hasattr(value, "value"):
                values[key] = value.value
        if lifecycle is not None:
            values["lifecycle"] = lifecycle
        if provenance is not None:
            values.update(provenance)
        self._append("executions", values)

    def record_executed_trade(self, trade: Any) -> None:
        values = trade.to_record() if hasattr(trade, "to_record") else dict(trade)
        self._append("executed_trades", values)

    def mature(
        self,
        events: Iterable[MarketEvent],
        candidate_indices: Iterable[int],
        *,
        target_points: float = 50,
        stop_points: float = 25,
    ) -> MaturedExperience:
        current_events = tuple(events)
        if not self._load_existing:
            return self._mature_live(
                current_events,
                candidate_indices,
                target_points=target_points,
                stop_points=stop_points,
            )
        if self._load_existing:
            stored_events = tuple(
                MarketEvent(
                    datetime.fromisoformat(record["timestamp_utc"]),
                    float(record["bid"]),
                    float(record["ask"]),
                    float(record["last"]),
                    float(record.get("volume", 0)),
                    frozenset(record.get("flags", ())),
                    record.get("source_sequence"),
                    record.get("symbol_context") or record.get("symbol"),
                    datetime.fromisoformat(record["session_open_utc"])
                    if record.get("session_open_utc")
                    else None,
                    datetime.fromisoformat(record["session_close_utc"])
                    if record.get("session_close_utc")
                    else None,
                    record.get("session_id_context"),
                    record.get("session_source"),
                    record.get("session_provenance"),
                    frozenset(record.get("session_quality_flags", ())),
                )
                for record in self.read_records("market_events")
                if record.get("session_id") == self.session_id
            )
        else:
            # LIVE already owns the current event stream in the observer. Reading
            # the append-only market history here would repeat the whole file.
            stored_events = ()
        by_key = {
            (_utc(event.timestamp_utc), event.source_sequence): event
            for event in (*stored_events, *current_events)
        }
        event_tuple = tuple(
            by_key[key]
            for key in sorted(by_key, key=lambda item: (item[0], item[1] is None, item[1] or -1))
        )
        current_indices = tuple(candidate_indices)
        if self._load_existing:
            opportunity_times = {
                record["timestamp_utc"]
                for record in self.read_records("opportunities")
                if record.get("session_id") == self.session_id
            }
            opportunity_times.update(
                _utc(current_events[index].timestamp_utc)
                for index in current_indices
                if 0 <= index < len(current_events)
            )
        else:
            opportunity_times = {
                _utc(current_events[index].timestamp_utc)
                for index in current_indices
                if 0 <= index < len(current_events)
            }
        index_by_timestamp = {
            _utc(event.timestamp_utc): index for index, event in enumerate(event_tuple)
        }
        eligible_indices = tuple(
            index_by_timestamp[timestamp]
            for timestamp in sorted(opportunity_times)
            if timestamp in index_by_timestamp
        )
        labels = (
            OfflineLabeler(target_points, stop_points, session_id=self.session_id)
            .label(event_tuple, eligible_indices)
            .labels
        )
        fresh = []
        for label in labels:
            key = (_utc(label.timestamp_utc), label.side.value)
            outcome = label.outcome.value
            previous = self._label_outcomes.get(key)
            if previous == outcome or (
                previous is not None and previous != LabelOutcome.UNRESOLVED.value
            ):
                continue
            self._label_outcomes[key] = outcome
            if label.outcome is not LabelOutcome.UNRESOLVED:
                self._matured.add(key)
            payload = _label_payload(label)
            payload["origin"] = self.origin
            self._append("labels", payload)
            fresh.append(label)
        return MaturedExperience(self.session_id, tuple(fresh), len(fresh))

    def _mature_live(
        self,
        events: tuple[MarketEvent, ...],
        candidate_indices: Iterable[int],
        *,
        target_points: float,
        stop_points: float,
    ) -> MaturedExperience:
        """Mature only new or unresolved LIVE candidates from current memory."""
        candidate_set = {index for index in candidate_indices if 0 <= index < len(events)}
        new_candidates = {index for index in candidate_set if index > self._live_candidate_cursor}
        if candidate_set:
            self._live_candidate_cursor = max(self._live_candidate_cursor, max(candidate_set))
        self._live_pending_candidates.update(new_candidates)
        labeler = OfflineLabeler(target_points, stop_points, session_id=self.session_id)
        fresh: list[OpportunityLabel] = []
        still_pending: set[int] = set()
        for index in sorted(self._live_pending_candidates):
            if index >= len(events) - 1:
                still_pending.add(index)
                continue
            labels = labeler.label(events[index:], [0]).labels
            unresolved = False
            for label in labels:
                key = (_utc(label.timestamp_utc), label.side.value)
                outcome = label.outcome.value
                unresolved = unresolved or label.outcome is LabelOutcome.UNRESOLVED
                previous = self._label_outcomes.get(key)
                if previous == outcome or (
                    previous is not None and previous != LabelOutcome.UNRESOLVED.value
                ):
                    continue
                self._label_outcomes[key] = outcome
                if label.outcome is not LabelOutcome.UNRESOLVED:
                    self._matured.add(key)
                payload = _label_payload(label)
                payload["origin"] = self.origin
                self._append("labels", payload)
                fresh.append(label)
            if unresolved:
                still_pending.add(index)
        self._live_pending_candidates = still_pending
        return MaturedExperience(self.session_id, tuple(fresh), len(fresh))

    def mature_batch(
        self,
        events: Iterable[MarketEvent],
        candidate_indices: Iterable[int],
        *,
        target_points: float = 50,
        stop_points: float = 25,
        final: bool = False,
    ) -> None:
        """Consume only new events; keep unresolved barriers on disk, never all session ticks.

        Reuse the offline labeler's exact entry/barrier semantics. A hit is finalized
        only after its timestamp group ends, so equal-time opposite hits stay ambiguous.
        This projection is advisory learning state; raw events remain authoritative.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        candidates = set(candidate_indices)
        labeler = OfflineLabeler(target_points, stop_points, session_id=self.session_id)
        path = self.root / f"labels-{self.session_id}.sqlite"
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS pending (timestamp TEXT, side TEXT, target REAL, "
                "stop REAL, payload TEXT, hit TEXT, hit_time TEXT, observed INTEGER DEFAULT 0, "
                "sequence INTEGER DEFAULT -1, "
                "PRIMARY KEY(timestamp, side, sequence))"
            )
            connection.execute("CREATE INDEX IF NOT EXISTS pending_target ON pending(side,target)")
            connection.execute("CREATE INDEX IF NOT EXISTS pending_stop ON pending(side,stop)")
            connection.execute("CREATE INDEX IF NOT EXISTS pending_hit ON pending(hit_time)")
            connection.execute("CREATE INDEX IF NOT EXISTS pending_observed ON pending(observed)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS outcomes (timestamp TEXT, side TEXT, outcome TEXT, "
                "sequence INTEGER DEFAULT -1, "
                "PRIMARY KEY(timestamp,side,sequence))"
            )
            for index, event in enumerate(events):
                timestamp = _utc(event.timestamp_utc)
                self._finalize_batch_hits(connection, timestamp)
                # Each candidate is first reported after a subsequent event exists.
                rows = connection.execute(
                    "SELECT timestamp, side, payload, sequence FROM pending WHERE observed=0"
                )
                for origin_time, side, raw, sequence in rows:
                    payload = json.loads(raw)
                    self._append("labels", payload)
                    connection.execute(
                        "INSERT OR IGNORE INTO outcomes VALUES (?,?,?,?)",
                        (origin_time, side, "UNRESOLVED", sequence),
                    )
                connection.execute("UPDATE pending SET observed=1 WHERE observed=0")
                for side in (LabelSide.LONG, LabelSide.SHORT):
                    barrier = _barrier_price(event, side)
                    if barrier is None:
                        continue
                    low = high = barrier
                    if _valid(event.bid) and _valid(event.ask):
                        low, high = min(low, event.bid, event.ask), max(high, event.bid, event.ask)
                    condition = (
                        ("target<=?", "stop>=?")
                        if side is LabelSide.LONG
                        else ("target>=?", "stop<=?")
                    )
                    bounds = (high, low) if side is LabelSide.LONG else (low, high)
                    rows = connection.execute(
                        "SELECT timestamp,target,stop,hit,hit_time,sequence FROM pending "
                        f"WHERE side=? AND {condition[0]} UNION "
                        "SELECT timestamp,target,stop,hit,hit_time,sequence FROM pending "
                        f"WHERE side=? AND {condition[1]}",
                        (side.value, bounds[0], side.value, bounds[1]),
                    )
                    for origin_time, target, stop, old_hit, old_time, sequence in rows:
                        tp, sl = labeler._barriers_hit(event, side, target, stop, barrier)
                        hit = "AMBIGUOUS" if tp and sl else "TP" if tp else "SL"
                        if old_hit and old_hit != hit:
                            hit = "AMBIGUOUS"
                        connection.execute(
                            "UPDATE pending SET hit=?,hit_time=? "
                            "WHERE timestamp=? AND side=? AND sequence=?",
                            (hit, old_time or timestamp, origin_time, side.value, sequence),
                        )
                if index in candidates:
                    for side in (LabelSide.LONG, LabelSide.SHORT):
                        label = labeler._label_candidate([event], 0, event, side)
                        if label is not None:
                            connection.execute(
                                "INSERT OR IGNORE INTO pending "
                                "(timestamp,side,target,stop,payload,sequence) "
                                "VALUES (?,?,?,?,?,?)",
                                (
                                    timestamp,
                                    side.value,
                                    label.target_price,
                                    label.stop_price,
                                    json.dumps(_label_payload(label)),
                                    event.source_sequence
                                    if event.source_sequence is not None
                                    else -1,
                                ),
                            )
            if final:
                self._finalize_batch_hits(connection, None)
            self._flush_appends()
        self._streaming_labels = True

    def _finalize_batch_hits(self, connection: sqlite3.Connection, before: str | None) -> None:
        condition = "hit_time IS NOT NULL" if before is None else "hit_time<?"
        parameters = () if before is None else (before,)
        rows = connection.execute(
            f"SELECT timestamp,side,payload,hit,hit_time,sequence FROM pending WHERE {condition}",
            parameters,
        )
        for timestamp, side, raw, hit, hit_time, sequence in rows:
            payload = json.loads(raw)
            payload.update(
                outcome=hit,
                outcome_timestamp_utc=hit_time,
                time_to_outcome_seconds=(
                    (
                        datetime.fromisoformat(hit_time) - datetime.fromisoformat(timestamp)
                    ).total_seconds()
                    if hit != "AMBIGUOUS"
                    else None
                ),
            )
            self._append("labels", payload)
            connection.execute(
                "INSERT OR REPLACE INTO outcomes VALUES (?,?,?,?)", (timestamp, side, hit, sequence)
            )
        connection.execute(
            f"DELETE FROM pending WHERE {condition}",
            parameters,
        )

    def read_records(self, stream: str) -> tuple[dict[str, Any], ...]:
        path = self.root / f"{stream}.jsonl"
        if not path.exists():
            return ()
        try:
            return _read_jsonl(path, caller=f"ExperienceStore.read_records:{stream}")
        except OSError as exc:
            raise ExperienceError(f"could not read experience stream: {path}") from exc

    def finalized_real_count(self, since: datetime | None = None) -> int:
        """Count unique finalized REAL labels; replay/synthetic data can never qualify."""
        return self._label_count(LabelOutcome.UNRESOLVED.value, since=since, inverse=True)

    def pending_real_count(self, since: datetime | None = None) -> int:
        """Count unique REAL labels awaiting future TP/SL/AMBIGUOUS evidence."""
        return self._label_count(LabelOutcome.UNRESOLVED.value, since=since)

    def _label_count(self, outcome: str, *, since: datetime | None, inverse: bool = False) -> int:
        if self.origin != "REAL":
            return 0
        if self._streaming_labels:
            with (
                closing(
                    sqlite3.connect(self.root / f"labels-{self.session_id}.sqlite")
                ) as connection,
                connection,
            ):
                operator = "!=" if inverse else "="
                cutoff_text = _utc(since) if since is not None else ""
                return connection.execute(
                    f"SELECT count(*) FROM outcomes WHERE outcome {operator} ? AND timestamp>?",
                    (outcome, cutoff_text),
                ).fetchone()[0]
        cutoff = since.astimezone(timezone.utc) if since is not None else None
        if self._load_existing:
            latest: dict[tuple[str, str], dict[str, Any]] = {}
            for record in self.read_records("labels"):
                if record.get("origin") == "REAL" and record.get("session_id") == self.session_id:
                    latest[(str(record["timestamp_utc"]), str(record["side"]))] = record
        else:
            latest = {
                key: {
                    "timestamp_utc": key[0],
                    "side": key[1],
                    "outcome": value,
                }
                for key, value in self._label_outcomes.items()
            }
        count = 0
        for record in latest.values():
            timestamp = datetime.fromisoformat(record["timestamp_utc"])
            if cutoff is not None and timestamp <= cutoff:
                continue
            matches = record.get("outcome") == outcome
            if matches != inverse:
                count += 1
        return count

    def dataset_result(self, *, feature_schema_version: str = FEATURE_SCHEMA_VERSION) -> Any:
        """Rebuild a causal supervised dataset from persisted opportunities and labels."""
        from ..domain import FeatureSnapshot
        from ..ml import build_datasets

        schema = feature_schema(feature_schema_version)
        if feature_schema_version == FEATURE_SCHEMA_VERSION:
            snapshots = tuple(
                FeatureSnapshot(
                    datetime.fromisoformat(record["timestamp_utc"]),
                    record["feature_schema_version"],
                    {str(key): float(value) for key, value in record["features"].items()},
                )
                for record in self.read_records("opportunities")
                if record.get("session_id") == self.session_id
            )
        else:
            engine = FeatureEngine(feature_schema_version)
            snapshots = tuple(
                engine.update(
                    MarketEvent(
                        timestamp_utc=datetime.fromisoformat(record["timestamp_utc"]),
                        bid=float(record["bid"]),
                        ask=float(record["ask"]),
                        last=float(record["last"]),
                        volume=float(record.get("volume", 0.0)),
                        flags=frozenset(record.get("flags", ())),
                        source_sequence=record.get("source_sequence"),
                        symbol_context=record.get("symbol_context") or record.get("symbol"),
                    )
                )
                for record in self.read_records("market_events")
                if record.get("session_id") == self.session_id
            )
        labels = tuple(
            OpportunityLabel(
                record.get("label_schema_version", LABEL_SCHEMA_VERSION),
                datetime.fromisoformat(record["timestamp_utc"]),
                LabelSide(record["side"]),
                float(record["entry_price"]),
                float(record["target_price"]),
                float(record["stop_price"]),
                LabelOutcome(record["outcome"]),
                (
                    datetime.fromisoformat(record["outcome_timestamp_utc"])
                    if record.get("outcome_timestamp_utc")
                    else None
                ),
                record.get("time_to_outcome_seconds"),
                record.get("source_sequence"),
                record.get("symbol_context"),
                record.get("session_id", self.session_id),
            )
            for record in self.read_records("labels")
            if record.get("session_id") == self.session_id
        )
        return build_datasets(
            snapshots,
            labels,
            origin_by_session={self.session_id: self.origin},
            feature_schema_version=schema.version,
        )


def _prediction_provenance(
    prediction: Prediction, *, cycle_id: str | None = None
) -> dict[str, Any]:
    """Return V2 identity fields without changing legacy prediction records."""
    if prediction.intelligence_version is None:
        return {"cycle_id": cycle_id} if cycle_id is not None else {}
    return {
        "intelligence_version": prediction.intelligence_version,
        "directional_model_id": prediction.directional_model_id,
        "confidence_model_id": prediction.confidence_model_id,
        "feature_schema": prediction.feature_schema_version,
        "prediction_id": prediction.prediction_id,
        "cycle_id": cycle_id,
    }


def _read_jsonl(path: Path, *, caller: str = "_read_jsonl") -> tuple[dict[str, Any], ...]:
    """Read recoverable JSONL records without allowing optional history to block LIVE."""
    try:
        stat = path.stat()
        cache_key = str(path.resolve())
        cached = _READ_CACHE.get(cache_key)
        if cached is not None and cached[:2] == (stat.st_mtime_ns, stat.st_size):
            return cached[2]
    except OSError:
        stat = None
        cache_key = str(path)
    started = perf_counter()
    malformed = 0
    non_objects = 0
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        raise
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        decoder = json.JSONDecoder()
        cursor = 0
        while cursor < len(line):
            try:
                record, end = decoder.raw_decode(line, cursor)
            except json.JSONDecodeError:
                malformed += 1
                warning_key = (str(path), line_number, line)
                if warning_key not in _WARNED_MALFORMED:
                    _WARNED_MALFORMED.add(warning_key)
                    _LOGGER.warning(
                        "ignored malformed experience history record file=%s line=%d",
                        path,
                        line_number,
                        extra={
                            "event": "malformed_jsonl",
                            "stream": path.name,
                            "line": line_number,
                        },
                    )
                break
            if isinstance(record, dict):
                records.append(record)
            else:
                non_objects += 1
                warning_key = (str(path), line_number, line)
                if warning_key not in _WARNED_MALFORMED:
                    _WARNED_MALFORMED.add(warning_key)
                    _LOGGER.warning(
                        "ignored non-object experience history record file=%s line=%d",
                        path,
                        line_number,
                        extra={
                            "event": "invalid_jsonl_record",
                            "stream": path.name,
                            "line": line_number,
                        },
                    )
            cursor = end
            while cursor < len(line) and line[cursor].isspace():
                cursor += 1
    try:
        byte_count = path.stat().st_size
    except OSError:
        byte_count = 0
    metric = {
        "caller": caller,
        "file": str(path),
        "bytes": byte_count,
        "records": len(records),
        "malformed_records": malformed,
        "non_object_records": non_objects,
        "duration_seconds": perf_counter() - started,
    }
    _SCAN_METRICS.append(metric)
    if stat is not None:
        _READ_CACHE[cache_key] = (stat.st_mtime_ns, stat.st_size, tuple(records))
    _LOGGER.info(
        "experience history scan",
        extra={"event": "experience_history_scan", **metric},
    )
    return tuple(records)
