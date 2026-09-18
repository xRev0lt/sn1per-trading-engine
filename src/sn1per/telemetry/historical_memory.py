"""Incremental, read-only historical pattern retrieval for Model Live."""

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

from ..domain import ExplanationSnapshot

INDEX_SCHEMA_VERSION = "pattern-memory-v1"
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
_ABSOLUTE_LEVEL_FEATURES = frozenset({"session_vwap", "ema_9", "ema_20", "ema_50"})
_CONTEXT_GROUPS = {
    "trend_state": "Trend",
    "momentum_state": "Momentum",
    "vwap_relation": "VWAP",
    "candle_trend_context": "Candle Structure",
    "volatility_state": "Volatility",
    "liquidity_activity_state": "Liquidity",
}


@dataclass(frozen=True, slots=True)
class HistoricalPattern:
    timestamp_utc: str
    session_id: str
    similarity: float
    decision: str
    outcome_long: str | None
    outcome_short: str | None
    outcome_long_finalized: bool
    outcome_short_finalized: bool
    model_id: str | None
    feature_schema: str | None
    dominant_context: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "session_id": self.session_id,
            "similarity": self.similarity,
            "decision": self.decision,
            "outcome_long": self.outcome_long,
            "outcome_short": self.outcome_short,
            "outcome_long_finalized": self.outcome_long_finalized,
            "outcome_short_finalized": self.outcome_short_finalized,
            "model_id": self.model_id,
            "feature_schema": self.feature_schema,
            "dominant_context": list(self.dominant_context),
        }


@dataclass(frozen=True, slots=True)
class PatternMemoryReport:
    state: str
    comparable_cases: int
    top_cases: tuple[HistoricalPattern, ...]
    long_success_rate: float | None
    short_success_rate: float | None
    finalized_outcomes: int
    coverage: float | None
    index_update_ms: float
    retrieval_ms: float
    index_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "comparable_cases": self.comparable_cases,
            "top_cases": [item.to_dict() for item in self.top_cases],
            "long_success_rate": self.long_success_rate,
            "short_success_rate": self.short_success_rate,
            "finalized_outcomes": self.finalized_outcomes,
            "coverage": self.coverage,
            "index_update_ms": self.index_update_ms,
            "retrieval_ms": self.retrieval_ms,
            "index_bytes": self.index_bytes,
        }


class PatternMemoryIndex:
    """SQLite analytical index updated from append-only REAL experience streams."""

    def __init__(self, data_root: str | Path) -> None:
        self.data_root = Path(data_root)
        self.experience_root = self.data_root / "experience"
        self.path = self.experience_root / "pattern_memory.sqlite"

    def retrieve(
        self,
        snapshot: ExplanationSnapshot | None,
        *,
        top_k: int = DEFAULT_TOP_K,
    ) -> PatternMemoryReport:
        if snapshot is None:
            return self._unavailable("selected prediction has no explanation snapshot")
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
        update_started = perf_counter()
        try:
            self.experience_root.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as connection, connection:
                self._configure(connection)
                self._create_schema(connection)
                self._ingest(connection)
                update_ms = (perf_counter() - update_started) * 1000
                rows = connection.execute(
                    "SELECT timestamp_utc, session_id, decision, model_id, feature_schema, "
                    "features_json, context_json, "
                    "(SELECT outcome FROM labels WHERE labels.session_id=cases.session_id "
                    "AND labels.timestamp_utc=cases.timestamp_utc AND side='LONG' "
                    "AND outcome_timestamp_utc<=?), "
                    "(SELECT outcome FROM labels WHERE labels.session_id=cases.session_id "
                    "AND labels.timestamp_utc=cases.timestamp_utc AND side='SHORT' "
                    "AND outcome_timestamp_utc<=?), "
                    "(SELECT finalized FROM labels WHERE labels.session_id=cases.session_id "
                    "AND labels.timestamp_utc=cases.timestamp_utc AND side='LONG' "
                    "AND outcome_timestamp_utc<=?), "
                    "(SELECT finalized FROM labels WHERE labels.session_id=cases.session_id "
                    "AND labels.timestamp_utc=cases.timestamp_utc AND side='SHORT' "
                    "AND outcome_timestamp_utc<=?) "
                    "FROM cases WHERE origin = 'REAL' AND timestamp_utc < ? "
                    "AND NOT (timestamp_utc = ? AND model_id = ?) "
                    "ORDER BY timestamp_utc DESC LIMIT 2000",
                    (
                        *([_timestamp(snapshot.timestamp_utc)] * 4),
                        _timestamp(snapshot.timestamp_utc),
                        _timestamp(snapshot.timestamp_utc),
                        snapshot.model_id,
                    ),
                ).fetchall()
                index_bytes = self.path.stat().st_size if self.path.exists() else 0
        except (OSError, sqlite3.Error, ValueError, TypeError):
            return self._unavailable("historical pattern index unavailable")

        stats: dict[str, tuple[int, float, float]] = {}
        for row in rows:
            for name, value in _json_object(row[5]).items():
                if (name in _ABSOLUTE_LEVEL_FEATURES or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    continue
                count, mean, m2 = stats.get(name, (0, 0.0, 0.0))
                count += 1
                delta = value - mean
                mean += delta / count
                stats[name] = (count, mean, m2 + delta * (value - mean))
        retrieval_started = perf_counter()
        target = _feature_map(snapshot)
        target_context = _context_groups(snapshot)
        scored: list[HistoricalPattern] = []
        for row in rows:
            candidate = _json_object(row[5])
            distance, compared = _distance(target, candidate, stats)
            if compared == 0:
                continue
            context = _matching_context(target_context, _json_object(row[6]), candidate)
            scored.append(
                HistoricalPattern(
                    timestamp_utc=str(row[0]),
                    session_id=str(row[1]),
                    similarity=1.0 / (1.0 + distance),
                    decision=str(row[2]),
                    outcome_long=str(row[7]) if row[7] is not None else None,
                    outcome_short=str(row[8]) if row[8] is not None else None,
                    outcome_long_finalized=bool(row[9]),
                    outcome_short_finalized=bool(row[10]),
                    model_id=str(row[3]) if row[3] is not None else None,
                    feature_schema=str(row[4]) if row[4] is not None else None,
                    dominant_context=context,
                )
            )
        scored.sort(key=lambda item: (-item.similarity, item.timestamp_utc, item.session_id))
        top_cases = tuple(scored[:top_k])
        finalized_long = [item for item in scored if item.outcome_long_finalized]
        finalized_short = [item for item in scored if item.outcome_short_finalized]
        finalized = len(finalized_long) + len(finalized_short)
        coverage = finalized / (2 * len(scored)) if scored else None
        state = (
            "UNAVAILABLE"
            if not scored
            else "INSUFFICIENT_HISTORY"
            if len(scored) < top_k
            else "LOW_COVERAGE"
            if finalized == 0 or coverage is not None and coverage < 0.25
            else "AVAILABLE"
        )
        return PatternMemoryReport(
            state="INDEXING" if self._catching_up else state,
            comparable_cases=len(scored),
            top_cases=top_cases,
            long_success_rate=_success_rate(finalized_long, "long"),
            short_success_rate=_success_rate(finalized_short, "short"),
            finalized_outcomes=finalized,
            coverage=coverage,
            index_update_ms=update_ms,
            retrieval_ms=(perf_counter() - retrieval_started) * 1000,
            index_bytes=index_bytes,
        )

    def _configure(self, connection: sqlite3.Connection) -> None:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")

    def _create_schema(self, connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cases (
                case_key TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                session_id TEXT NOT NULL,
                origin TEXT NOT NULL,
                decision TEXT NOT NULL,
                model_id TEXT,
                feature_schema TEXT,
                features_json TEXT NOT NULL,
                context_json TEXT NOT NULL,
                outcome_long TEXT,
                outcome_short TEXT,
                outcome_long_finalized INTEGER NOT NULL DEFAULT 0,
                outcome_short_finalized INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS cases_context_idx ON cases(session_id,timestamp_utc);
            CREATE INDEX IF NOT EXISTS cases_time_idx ON cases(origin, timestamp_utc);
            CREATE TABLE IF NOT EXISTS labels (
                label_key TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                session_id TEXT NOT NULL,
                side TEXT NOT NULL,
                outcome TEXT,
                finalized INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS feature_stats (
                name TEXT PRIMARY KEY,
                count INTEGER NOT NULL,
                mean REAL NOT NULL,
                m2 REAL NOT NULL
            );
            """
        )
        columns = {row[1] for row in connection.execute("PRAGMA table_info(labels)")}
        if "outcome_timestamp_utc" not in columns:
            connection.execute("ALTER TABLE labels ADD COLUMN outcome_timestamp_utc TEXT")
            # Re-read label provenance once to migrate a pre-causality analytical index.
            connection.execute("DELETE FROM metadata WHERE key='offset:labels'")
        connection.execute("CREATE INDEX IF NOT EXISTS pattern_labels_lookup "
                           "ON labels(session_id,timestamp_utc,side)")
        connection.execute(
            "INSERT OR IGNORE INTO metadata(key, value) VALUES ('schema_version', ?)",
            (INDEX_SCHEMA_VERSION,),
        )
        connection.commit()

    def _ingest(self, connection: sqlite3.Connection) -> None:
        self._catching_up = False
        for stream in ("opportunities", "labels", "explanations"):
            path = self.experience_root / f"{stream}.jsonl"
            offset_key = f"offset:{stream}"
            offset = int(
                connection.execute("SELECT value FROM metadata WHERE key = ?", (offset_key,))
                .fetchone()[0]
                if connection.execute(
                    "SELECT 1 FROM metadata WHERE key = ?", (offset_key,)
                ).fetchone()
                else 0
            )
            if not path.exists():
                continue
            size = path.stat().st_size
            if size < offset:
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
                    if isinstance(record, dict):
                        self._ingest_record(connection, stream, record)
                self._catching_up |= next_offset < path.stat().st_size
            connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (offset_key, str(next_offset)),
            )
        connection.commit()

    def _ingest_record(
        self, connection: sqlite3.Connection, stream: str, record: dict[str, Any]
    ) -> None:
        if record.get("origin") != "REAL":
            return
        session_id = str(record.get("session_id", ""))
        timestamp = str(record.get("timestamp_utc", ""))
        if not session_id or not timestamp:
            return
        if stream == "opportunities":
            features = _json_object(record.get("features"))
            key = f"{session_id}|{timestamp}|{record.get('decision_side', 'NONE')}"
            connection.execute(
                "INSERT INTO cases(case_key, timestamp_utc, session_id, origin, decision, "
                "model_id, feature_schema, features_json, context_json) VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(case_key) DO UPDATE SET model_id=excluded.model_id, "
                "feature_schema=excluded.feature_schema, features_json=excluded.features_json",
                (
                    key,
                    timestamp,
                    session_id,
                    "REAL",
                    str(record.get("decision_side", "NONE")),
                    record.get("model_id"),
                    record.get("feature_schema_version"),
                    json.dumps(features, sort_keys=True, separators=(",", ":")),
                    "{}",
                ),
            )
        elif stream == "labels":
            side = str(record.get("side", ""))
            key = f"{session_id}|{timestamp}|{side}"
            outcome = record.get("outcome")
            finalized = int(outcome in {"TP", "SL", "AMBIGUOUS"})
            connection.execute(
                "INSERT INTO labels(label_key,timestamp_utc,session_id,side,outcome,finalized, "
                "outcome_timestamp_utc) VALUES(?,?,?,?,?,?,?) ON CONFLICT(label_key) DO UPDATE SET "
                "outcome=excluded.outcome, "
                "finalized=excluded.finalized, "
                "outcome_timestamp_utc=excluded.outcome_timestamp_utc",
                (key, timestamp, session_id, side, outcome, finalized,
                 record.get("outcome_timestamp_utc")),
            )
        elif stream == "explanations":
            # Explanations are optional enrichment; no case is created from them alone.
            connection.execute(
                "UPDATE cases SET context_json = ? WHERE timestamp_utc = ? AND session_id = ?",
                (
                    json.dumps(
                        {
                            "market_context": record.get("market_context", {}),
                            "semantic_signals": record.get("semantic_signals", []),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    timestamp,
                    session_id,
                ),
            )

    def _unavailable(self, _reason: str) -> PatternMemoryReport:
        return PatternMemoryReport("UNAVAILABLE", 0, (), None, None, 0, None, 0.0, 0.0, 0)


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _feature_map(snapshot: ExplanationSnapshot) -> dict[str, float]:
    return {
        item.name: float(item.transformed_value)
        for item in snapshot.features
        if (
            item.name not in _ABSOLUTE_LEVEL_FEATURES
            and item.transformed_value is not None
            and math.isfinite(float(item.transformed_value))
        )
    }


def _distance(
    target: dict[str, float], candidate: dict[str, Any], stats: dict[str, tuple[int, float, float]]
) -> tuple[float, int]:
    values = []
    for name, value in target.items():
        other = candidate.get(name)
        if not isinstance(other, (int, float)) or not math.isfinite(float(other)):
            continue
        count, mean, _ = stats.get(name, (0, 0.0, 0.0))
        scale = 1.0
        if count > 1:
            _, _, m2 = stats.get(name, (0, 0.0, 0.0))
            scale = math.sqrt(max(m2 / (count - 1), 0.0)) or 1.0
        values.append((float(value) - float(other)) / scale)
    if not values:
        return 0.0, 0
    return math.sqrt(sum(item * item for item in values) / len(values)), len(values)


def _context_groups(
    snapshot: ExplanationSnapshot,
) -> set[str]:
    groups = {
        signal.name
        for signal in snapshot.semantic_signals
        if signal.state.value not in {"UNAVAILABLE", "NEUTRAL"}
    }
    groups.update(
        group
        for name, value in snapshot.market_context.items()
        if value is not None
        for group in [_CONTEXT_GROUPS.get(name)]
        if group is not None
    )
    return groups


def _matching_context(
    target: set[str], context: dict[str, Any], features: dict[str, Any]
) -> tuple[str, ...]:
    del features
    signals = {
        str(item.get("name"))
        for item in context.get("semantic_signals", ())
        if isinstance(item, dict) and item.get("state") not in {"UNAVAILABLE", "NEUTRAL"}
    }
    market_context = context.get("market_context", {})
    if isinstance(market_context, dict):
        signals.update(
            group
            for name, value in market_context.items()
            if value is not None
            for group in [_CONTEXT_GROUPS.get(str(name))]
            if group is not None
        )
    return tuple(sorted(signals & target))


def _success_rate(cases: list[HistoricalPattern], side: str) -> float | None:
    outcomes = [getattr(item, f"outcome_{side}") for item in cases]
    outcomes = [outcome for outcome in outcomes if outcome in {"TP", "SL"}]
    if not outcomes:
        return None
    return sum(outcome == "TP" for outcome in outcomes) / len(outcomes)


def retrieve_pattern_memory(
    data_root: str | Path,
    snapshot: ExplanationSnapshot | None,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> PatternMemoryReport:
    """Read-only convenience entrypoint used by the Model Live presentation."""
    return PatternMemoryIndex(data_root).retrieve(snapshot, top_k=top_k)
