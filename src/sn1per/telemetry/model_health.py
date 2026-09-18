"""Grounded, incremental Model Live health diagnostics."""

# SQL statements and compact diagnostic payloads intentionally remain readable.
# ruff: noqa: E501

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from ..domain import ExplanationSnapshot, explanation_feature_group

HEALTH_SCHEMA_VERSION = "model-health-v1"
_CURRENT_WINDOW = 50
_REFERENCE_WINDOW = 200
_ABSOLUTE_LEVEL_FEATURES = frozenset({"session_vwap", "ema_9", "ema_20", "ema_50"})
_GROUPS = (
    "Trend", "Momentum", "VWAP", "Candle Structure", "Volatility", "Liquidity",
    "Microstructure", "Session Context",
)


@dataclass(frozen=True, slots=True)
class ModelHealthSnapshot:
    model_id: str
    feature_schema: str
    evaluated_at: str
    data_freshness_seconds: float | None
    real_sample_count: int
    probability_health: dict[str, object]
    directional_balance: dict[str, float]
    explanation_coverage: float | None
    feature_drift: dict[str, dict[str, object]]
    semantic_group_drift: dict[str, float | None]
    confidence_entropy: dict[str, float | None]
    calibration: dict[str, float | int | None]
    executed_performance: dict[str, object]
    reference: dict[str, object]
    state: str
    reasons: tuple[str, ...]
    update_latency_ms: float
    read_latency_ms: float
    storage_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "health_schema_version": HEALTH_SCHEMA_VERSION,
            "model_id": self.model_id,
            "feature_schema": self.feature_schema,
            "evaluated_at": self.evaluated_at,
            "data_freshness_seconds": self.data_freshness_seconds,
            "real_sample_count": self.real_sample_count,
            "probability_health": self.probability_health,
            "directional_balance": self.directional_balance,
            "explanation_coverage": self.explanation_coverage,
            "feature_drift": self.feature_drift,
            "semantic_group_drift": self.semantic_group_drift,
            "confidence_entropy": self.confidence_entropy,
            "calibration": self.calibration,
            "executed_performance": self.executed_performance,
            "reference": self.reference,
            "state": self.state,
            "reasons": list(self.reasons),
            "update_latency_ms": self.update_latency_ms,
            "read_latency_ms": self.read_latency_ms,
            "storage_bytes": self.storage_bytes,
        }


class ModelHealthIndex:
    """Incremental REAL analytical index; it never participates in inference."""

    def __init__(self, data_root: str | Path) -> None:
        self.data_root = Path(data_root)
        self.experience_root = self.data_root / "experience"
        self.path = self.experience_root / "model_health.sqlite"

    def evaluate(
        self,
        snapshot: ExplanationSnapshot | None,
        *,
        telemetry_age_seconds: float | None = None,
        evaluated_at: datetime | None = None,
        as_of_utc: datetime | None = None,
        recent_explanation_coverage: float | None = None,
    ) -> ModelHealthSnapshot:
        now = evaluated_at or datetime.now(timezone.utc)
        if snapshot is None:
            return self._empty(now, "UNAVAILABLE", ("NO_SELECTED_SNAPSHOT",))
        update_started = perf_counter()
        try:
            self.experience_root.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as connection, connection:
                self._configure(connection)
                self._create_schema(connection)
                self._ingest(connection)
                update_ms = (perf_counter() - update_started) * 1000
                samples = connection.execute(
                    "SELECT timestamp_utc, p_long, p_short, decision, features_json, "
                    "(SELECT outcome FROM labels WHERE labels.session_id=samples.session_id "
                    "AND labels.timestamp_utc=samples.timestamp_utc AND side='LONG' "
                    "AND outcome_timestamp_utc<=?), "
                    "(SELECT outcome FROM labels WHERE labels.session_id=samples.session_id "
                    "AND labels.timestamp_utc=samples.timestamp_utc AND side='SHORT' "
                    "AND outcome_timestamp_utc<=?) FROM samples WHERE origin='REAL' "
                    "AND model_id=? AND feature_schema=? AND timestamp_utc <= ? "
                    "ORDER BY timestamp_utc DESC LIMIT ?",
                    (
                        _timestamp(as_of_utc or snapshot.timestamp_utc),
                        _timestamp(as_of_utc or snapshot.timestamp_utc),
                        snapshot.model_id,
                        snapshot.feature_schema,
                        _timestamp(snapshot.timestamp_utc),
                        _CURRENT_WINDOW + _REFERENCE_WINDOW,
                    ),
                ).fetchall()
                storage_bytes = self.path.stat().st_size if self.path.exists() else 0
        except (OSError, sqlite3.Error, ValueError, TypeError):
            return self._empty(now, "UNAVAILABLE", ("HEALTH_INDEX_UNAVAILABLE",))

        read_started = perf_counter()
        recent = list(reversed(samples[:_CURRENT_WINDOW]))
        reference = list(reversed(samples[_CURRENT_WINDOW:]))
        if not recent:
            return self._empty(
                now, "INDEXING" if self._catching_up else "INSUFFICIENT_DATA",
                ("INDEX_CATCHING_UP",) if self._catching_up else ("INSUFFICIENT_REAL_SAMPLES",),
                update_ms,
            )
        features = _feature_maps(recent)
        reference_features = _feature_maps(reference)
        feature_drift = _feature_drift(features, reference_features)
        semantic_drift = _semantic_drift(feature_drift)
        probabilities = _probability_health(recent)
        balance = _directional_balance(recent)
        entropy = _entropy_health(recent)
        calibration = _calibration(recent)
        reasons: list[str] = ["INDEX_CATCHING_UP"] if self._catching_up else []
        max_drift = max(
            (float(item["score"]) for item in feature_drift.values()), default=0.0
        )
        if len(recent) < 5:
            reasons.append("INSUFFICIENT_REAL_SAMPLES")
        if not reference:
            reasons.append("REFERENCE_BASELINE_INSUFFICIENT")
        if max_drift >= 2.0:
            reasons.append("FEATURE_DRIFT_HIGH")
        if probabilities.get("directional_collapse"):
            reasons.append("DIRECTIONAL_COLLAPSE")
        if probabilities.get("probability_compression"):
            reasons.append("PROBABILITY_COMPRESSION")
        if probabilities.get("probability_saturation"):
            reasons.append("PROBABILITY_SATURATION")
        if calibration["sample_count"] and float(calibration["brier_score"] or 0) > 0.30:
            reasons.append("CALIBRATION_DEGRADED")
        if telemetry_age_seconds is not None and telemetry_age_seconds > 30:
            reasons.append("STALE_DATA")
        explanation_coverage = recent_explanation_coverage
        if explanation_coverage is None:
            if snapshot.long_explanation is not None and snapshot.short_explanation is not None:
                explanation_coverage = 1.0
            elif snapshot.long_explanation is not None or snapshot.short_explanation is not None:
                explanation_coverage = 0.5
            else:
                explanation_coverage = 0.0
        if explanation_coverage < 0.5:
            reasons.append("EXPLANATION_COVERAGE_LOW")
        reasons = sorted(set(reasons))
        state = "INDEXING" if self._catching_up else _health_state(reasons, bool(reference), len(recent))
        return ModelHealthSnapshot(
            model_id=snapshot.model_id,
            feature_schema=snapshot.feature_schema,
            evaluated_at=_timestamp(now),
            data_freshness_seconds=telemetry_age_seconds,
            real_sample_count=len(recent),
            probability_health=probabilities,
            directional_balance=balance,
            explanation_coverage=explanation_coverage,
            feature_drift=feature_drift,
            semantic_group_drift=semantic_drift,
            confidence_entropy=entropy,
            calibration=calibration,
            executed_performance={"state": "UNAVAILABLE", "reason": "NO_BROKER_OUTCOME_JOIN"},
            reference={
                "source": "TRAILING_REAL_BASELINE",
                "sample_count": len(reference),
                "window": _REFERENCE_WINDOW,
                "period_start": reference[0][0] if reference else None,
                "period_end": reference[-1][0] if reference else None,
                "session_coverage": len({row[0] for row in reference}),
                "model_id": snapshot.model_id,
                "feature_schema": snapshot.feature_schema,
                "model_age": "UNAVAILABLE",
            },
            state=state,
            reasons=tuple(reasons),
            update_latency_ms=update_ms,
            read_latency_ms=(perf_counter() - read_started) * 1000,
            storage_bytes=storage_bytes,
        )

    def _configure(self, connection: sqlite3.Connection) -> None:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")

    def _create_schema(self, connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS samples (
                sample_key TEXT PRIMARY KEY, timestamp_utc TEXT NOT NULL,
                session_id TEXT NOT NULL, origin TEXT NOT NULL, model_id TEXT,
                feature_schema TEXT, p_long REAL, p_short REAL, decision TEXT,
                features_json TEXT NOT NULL, outcome_long TEXT, outcome_short TEXT
            );
            CREATE INDEX IF NOT EXISTS health_samples_idx
                ON samples(origin, model_id, feature_schema, timestamp_utc);
            CREATE TABLE IF NOT EXISTS labels (
                label_key TEXT PRIMARY KEY, timestamp_utc TEXT NOT NULL,
                session_id TEXT NOT NULL, side TEXT NOT NULL, outcome TEXT,
                outcome_timestamp_utc TEXT
            );
            """
        )
        connection.execute("CREATE INDEX IF NOT EXISTS health_labels_lookup "
                           "ON labels(session_id,timestamp_utc,side)")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(labels)")}
        if "outcome_timestamp_utc" not in columns:
            connection.execute("ALTER TABLE labels ADD COLUMN outcome_timestamp_utc TEXT")
        connection.execute(
            "INSERT OR IGNORE INTO metadata(key,value) VALUES('schema_version',?)",
            (HEALTH_SCHEMA_VERSION,),
        )
        connection.commit()

    def _ingest(self, connection: sqlite3.Connection) -> None:
        self._catching_up = False
        for stream in ("predictions", "opportunities", "labels"):
            path = self.experience_root / f"{stream}.jsonl"
            key = f"offset:{stream}"
            row = connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
            offset = int(row[0]) if row else 0
            if not path.exists():
                continue
            if path.stat().st_size < offset:
                offset = 0
            next_offset = offset
            with path.open("rb") as handle:
                handle.seek(offset)
                for _ in range(5000):
                    line = handle.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    next_offset = handle.tell()
                    try:
                        record = json.loads(line.decode("utf-8-sig"))
                    except (json.JSONDecodeError, UnicodeError):
                        continue
                    if isinstance(record, dict) and record.get("origin") == "REAL":
                        self._ingest_record(connection, stream, record)
                self._catching_up |= next_offset < path.stat().st_size
            connection.execute(
                "INSERT INTO metadata(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(next_offset)),
            )
        connection.commit()

    def _ingest_record(self, connection: sqlite3.Connection, stream: str, record: dict[str, Any]) -> None:
        session = str(record.get("session_id", ""))
        timestamp = str(record.get("timestamp_utc", ""))
        if not session or not timestamp:
            return
        if stream == "predictions":
            key = f"{session}|{timestamp}|{record.get('model_id', '')}"
            connection.execute(
                "INSERT INTO samples(sample_key,timestamp_utc,session_id,origin,model_id,feature_schema,p_long,p_short,decision,features_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(sample_key) DO UPDATE SET p_long=excluded.p_long,p_short=excluded.p_short",
                (
                    key, timestamp, session, "REAL", record.get("model_id"),
                    record.get("feature_schema_version"), record.get("p_long"),
                    record.get("p_short"), "NONE", "{}",
                ),
            )
        elif stream == "opportunities":
            key = f"{session}|{timestamp}|{record.get('model_id', '')}"
            connection.execute(
                "INSERT INTO samples(sample_key,timestamp_utc,session_id,origin,model_id,feature_schema,decision,features_json) "
                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(sample_key) DO UPDATE SET decision=excluded.decision,features_json=excluded.features_json",
                (
                    key, timestamp, session, "REAL", record.get("model_id"),
                    record.get("feature_schema_version"), record.get("decision_side", "NONE"),
                    json.dumps(_json_object(record.get("features")), sort_keys=True, separators=(",", ":")),
                ),
            )
        else:
            side = str(record.get("side", ""))
            connection.execute(
                "INSERT INTO labels(label_key,timestamp_utc,session_id,side,outcome,outcome_timestamp_utc) "
                "VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(label_key) DO UPDATE SET outcome=excluded.outcome, "
                "outcome_timestamp_utc=excluded.outcome_timestamp_utc",
                (
                    f"{session}|{timestamp}|{side}", timestamp, session, side,
                    record.get("outcome"), record.get("outcome_timestamp_utc"),
                ),
            )

    def _empty(
        self,
        now: datetime,
        state: str,
        reasons: tuple[str, ...],
        update_ms: float = 0.0,
    ) -> ModelHealthSnapshot:
        return ModelHealthSnapshot(
            "UNAVAILABLE", "UNAVAILABLE", _timestamp(now), None, 0, {}, {}, None,
            {}, {group: None for group in _GROUPS}, {}, {"sample_count": 0, "brier_score": None, "calibration_gap": None},
            {"state": "UNAVAILABLE"}, {"source": "UNAVAILABLE"}, state, reasons,
            update_ms, 0.0, 0,
        )


def evaluate_model_health(
    data_root: str | Path,
    snapshot: ExplanationSnapshot | None,
    *,
    telemetry_age_seconds: float | None = None,
    as_of_utc: datetime | None = None,
    recent_explanation_coverage: float | None = None,
) -> ModelHealthSnapshot:
    return ModelHealthIndex(data_root).evaluate(
        snapshot,
        telemetry_age_seconds=telemetry_age_seconds,
        as_of_utc=as_of_utc,
        recent_explanation_coverage=recent_explanation_coverage,
    )


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _feature_maps(rows: list[tuple[Any, ...]]) -> list[dict[str, float]]:
    return [
        {
            str(name): float(value)
            for name, value in _json_object(row[4]).items()
            if str(name) not in _ABSOLUTE_LEVEL_FEATURES
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        }
        for row in rows
    ]


def _feature_drift(
    current: list[dict[str, float]], reference: list[dict[str, float]]
) -> dict[str, dict[str, object]]:
    names = sorted({name for row in current + reference for name in row})
    result: dict[str, dict[str, object]] = {}
    for name in names:
        values = [row[name] for row in current if name in row]
        baseline = [row[name] for row in reference if name in row]
        if not values or not baseline:
            result[name] = {"score": 0.0, "status": "UNAVAILABLE", "current": len(values), "reference": len(baseline)}
            continue
        mean_current = sum(values) / len(values)
        mean_reference = sum(baseline) / len(baseline)
        variance = sum((item - mean_reference) ** 2 for item in baseline) / max(1, len(baseline) - 1)
        score = abs(mean_current - mean_reference) / (math.sqrt(variance) or 1.0)
        result[name] = {
            "score": score,
            "status": "DRIFT" if score >= 2.0 else "WATCH" if score >= 1.0 else "OK",
            "current": mean_current,
            "reference": mean_reference,
        }
    return result


def _semantic_drift(feature_drift: dict[str, dict[str, object]]) -> dict[str, float | None]:
    grouped: dict[str, list[float]] = {group: [] for group in _GROUPS}
    for name, item in feature_drift.items():
        group = explanation_feature_group(name).value
        if group in grouped and item["status"] != "UNAVAILABLE":
            grouped[group].append(float(item["score"]))
    return {group: (sum(values) / len(values) if values else None) for group, values in grouped.items()}


def _probability_health(rows: list[tuple[Any, ...]]) -> dict[str, object]:
    p_long = [float(row[1]) for row in rows if row[1] is not None]
    p_short = [float(row[2]) for row in rows if row[2] is not None]
    decisions = [str(row[3]) for row in rows]
    edges = [a - b for a, b in zip(p_long, p_short, strict=False)]
    active = [item for item in decisions if item in {"LONG", "SHORT"}]
    long_rate = active.count("LONG") / len(active) if active else 0.0
    short_rate = active.count("SHORT") / len(active) if active else 0.0
    saturated = [item for item in p_long + p_short if item <= 0.02 or item >= 0.98]
    return {
        "p_long_mean": sum(p_long) / len(p_long) if p_long else None,
        "p_short_mean": sum(p_short) / len(p_short) if p_short else None,
        "edge_mean": sum(edges) / len(edges) if edges else None,
        "directional_collapse": bool(active) and max(long_rate, short_rate) >= 0.9,
        "probability_compression": bool(edges) and sum(abs(item) for item in edges) / len(edges) < 0.05,
        "probability_saturation": bool(p_long or p_short)
        and len(saturated) / len(p_long + p_short) >= 0.8,
    }


def _directional_balance(rows: list[tuple[Any, ...]]) -> dict[str, float]:
    decisions = [str(row[3]) for row in rows]
    total = len(decisions) or 1
    return {side: decisions.count(side) / total for side in ("LONG", "SHORT", "NONE")}


def _entropy_health(rows: list[tuple[Any, ...]]) -> dict[str, float | None]:
    values = []
    for row in rows:
        if row[1] is None or row[2] is None:
            continue
        probabilities = [float(row[1]), float(row[2])]
        total = sum(probabilities)
        if total <= 0:
            continue
        probabilities = [item / total for item in probabilities]
        values.append(-sum(item * math.log(item, 2) for item in probabilities if item > 0))
    return {"mean_binary_entropy": sum(values) / len(values) if values else None}


def _calibration(rows: list[tuple[Any, ...]]) -> dict[str, float | int | None]:
    pairs: list[tuple[float, float]] = []
    for row in rows:
        decision = str(row[3])
        probability = row[1] if decision == "LONG" else row[2] if decision == "SHORT" else None
        outcome = row[5] if decision == "LONG" else row[6] if decision == "SHORT" else None
        if probability is None or outcome not in {"TP", "SL"}:
            continue
        pairs.append((float(probability), 1.0 if outcome == "TP" else 0.0))
    if not pairs:
        return {"sample_count": 0, "brier_score": None, "calibration_gap": None}
    brier = sum((probability - target) ** 2 for probability, target in pairs) / len(pairs)
    return {
        "sample_count": len(pairs),
        "brier_score": brier,
        "calibration_gap": abs(sum(probability for probability, _ in pairs) / len(pairs) - sum(target for _, target in pairs) / len(pairs)),
    }


def _health_state(reasons: list[str], has_reference: bool, sample_count: int) -> str:
    if sample_count < 5:
        return "INSUFFICIENT_DATA"
    if not has_reference:
        return "INSUFFICIENT_DATA"
    if any(reason in reasons for reason in ("FEATURE_DRIFT_HIGH", "DIRECTIONAL_COLLAPSE")):
        return "DRIFT"
    if "CALIBRATION_DEGRADED" in reasons or "STALE_DATA" in reasons:
        return "DEGRADED"
    if reasons:
        return "WATCH"
    return "HEALTHY"
