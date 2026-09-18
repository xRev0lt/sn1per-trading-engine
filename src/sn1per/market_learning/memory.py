"""Append-free, deterministic aggregation of state-linked experience."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

from ..labels.contracts import OpportunityLabel
from .state import MarketState

EXPERIENCE_MEMORY_SCHEMA_VERSION = "experience-memory-v2"


@dataclass(frozen=True, slots=True)
class StateOutcomeObservation:
    state_id: str
    timestamp_utc: datetime
    session_id: str
    side: str
    outcome: str
    gross_points: float = 0.0
    model_id: str | None = None
    confidence: float | None = None
    prediction_long: float | None = None
    prediction_short: float | None = None
    opportunity_id: str | None = None


@dataclass(frozen=True, slots=True)
class ExperienceSummary:
    state_id: str
    occurrence_count: int
    long_tp_before_sl_rate: float | None
    short_tp_before_sl_rate: float | None
    expectancy: float | None
    recency_utc: datetime | None
    confidence: float | None
    outcome_distribution: dict[str, int]
    sessions: tuple[str, ...]
    recent_occurrence_count: int = 0
    recent_expectancy: float | None = None
    confidence_score: float | None = None


@dataclass(frozen=True, slots=True)
class _StoredState:
    state_id: str
    timestamp_utc: datetime
    session_id: str | None


class ExperienceMemory:
    """Deduplicated state -> decision -> outcome memory, separate from policy."""

    def __init__(self) -> None:
        self._observations: dict[str, list[StateOutcomeObservation]] = {}
        self._seen: dict[tuple[str, str, str, str], StateOutcomeObservation] = {}
        self._state_vectors: dict[tuple[str, str], tuple[float, ...]] = {}
        self._state_records: dict[tuple[str, str], _StoredState] = {}
        self._state_by_id: dict[str, dict[str, str]] = {}
        self._transitions: dict[tuple[str, int], list[str]] = {}
        self._transition_seen: set[tuple[str, str, int]] = set()

    @property
    def schema_version(self) -> str:
        return EXPERIENCE_MEMORY_SCHEMA_VERSION

    def observe(self, observation: StateOutcomeObservation) -> None:
        timestamp = observation.timestamp_utc.astimezone(timezone.utc)
        key = (
            observation.state_id,
            observation.session_id,
            timestamp.isoformat(),
            observation.side,
        )
        normalized = StateOutcomeObservation(
            observation.state_id,
            timestamp,
            observation.session_id,
            observation.side,
            observation.outcome,
            observation.gross_points,
            observation.model_id,
            observation.confidence,
            observation.prediction_long,
            observation.prediction_short,
            observation.opportunity_id,
        )
        previous = self._seen.get(key)
        if previous is not None:
            rows = self._observations[previous.state_id]
            rows[rows.index(previous)] = normalized
            self._seen[key] = normalized
            return
        self._seen[key] = normalized
        self._observations.setdefault(observation.state_id, []).append(normalized)

    def summaries(self) -> tuple[ExperienceSummary, ...]:
        output = []
        for state_id, rows in sorted(self._observations.items()):
            counts = {
                outcome: sum(row.outcome == outcome for row in rows)
                for outcome in ("TP", "SL", "AMBIGUOUS", "UNRESOLVED")
            }

            def rate(side: str) -> float | None:
                eligible = [row for row in rows if row.side == side and row.outcome in ("TP", "SL")]
                return (
                    sum(row.outcome == "TP" for row in eligible) / len(eligible)
                    if eligible
                    else None
                )

            points = [row.gross_points for row in rows if row.outcome in ("TP", "SL", "AMBIGUOUS")]
            confidences = [row.confidence for row in rows if row.confidence is not None]
            latest = max((row.timestamp_utc for row in rows), default=None)
            output.append(
                ExperienceSummary(
                    state_id,
                    len(rows),
                    rate("LONG"),
                    rate("SHORT"),
                    sum(points) / len(points) if points else None,
                    latest,
                    sum(confidences) / len(confidences) if confidences else None,
                    counts,
                    tuple(sorted({row.session_id for row in rows})),
                    sum(row.timestamp_utc >= latest - _RECENT_WINDOW for row in rows)
                    if latest is not None
                    else 0,
                    _expectancy(
                        [
                            row
                            for row in rows
                            if latest is not None
                            and row.timestamp_utc >= latest - _RECENT_WINDOW
                        ]
                    ),
                    _confidence_score(rows, latest),
                )
            )
        return tuple(output)

    @property
    def observation_count(self) -> int:
        return sum(len(rows) for rows in self._observations.values())

    @property
    def observations(self) -> tuple[StateOutcomeObservation, ...]:
        return tuple(row for rows in self._observations.values() for row in rows)

    def ingest(
        self,
        states: Iterable[MarketState],
        labels: Iterable[OpportunityLabel] = (),
        *,
        predictions: Iterable[dict[str, object]] = (),
        decisions: Iterable[dict[str, object]] = (),
        origin: str = "REAL",
    ) -> int:
        """Link causal states to future outcomes without mutating source data."""
        if origin != "REAL":
            return 0
        state_rows = tuple(states)
        by_key: dict[tuple[str, str], MarketState] = {}
        by_timestamp: dict[datetime, list[MarketState]] = {}
        for state in state_rows:
            session = state.session_id or "unknown"
            key = (session, state.timestamp_utc.astimezone(timezone.utc).isoformat())
            by_key[key] = state
            by_timestamp.setdefault(state.timestamp_utc.astimezone(timezone.utc), []).append(state)
            self._state_vectors[key] = _state_vector(state)
            self._state_records[key] = _StoredState(
                state.state_id, state.timestamp_utc, state.session_id
            )
            self._state_by_id[state.state_id] = dict(state.concepts)
        prediction_by_time = tuple(predictions)
        decision_by_time = tuple(decisions)
        linked = 0
        for label in labels:
            label_time = label.timestamp_utc.astimezone(timezone.utc)
            candidates = by_timestamp.get(label_time, [])
            if label.session_id:
                candidates = [item for item in candidates if item.session_id == label.session_id]
            if len(candidates) != 1 or (
                label.outcome_timestamp_utc is not None
                and label.outcome_timestamp_utc.astimezone(timezone.utc) <= label_time
            ):
                continue
            state = candidates[0]
            prediction = _record_for_state(prediction_by_time, label_time, state.session_id)
            decision = _record_for_state(decision_by_time, label_time, state.session_id)
            gross_points = _label_points(label)
            self.observe(
                StateOutcomeObservation(
                    state.state_id,
                    label_time,
                    label.session_id or state.session_id or "unknown",
                    label.side.value,
                    label.outcome.value,
                    gross_points,
                    _text(prediction.get("model_id")),
                    _number_or_none(prediction.get("confidence")),
                    _number_or_none(prediction.get("p_long")),
                    _number_or_none(prediction.get("p_short")),
                    _text(decision.get("opportunity_id")),
                )
            )
            linked += 1
        self.record_transitions(state_rows)
        return linked

    def query_similar(
        self, state: MarketState, *, limit: int = 10, half_life_seconds: float = 86_400.0
    ) -> "SimilarityQueryResult":
        return self.similar(state, limit=limit, half_life_seconds=half_life_seconds)

    def record_transitions(
        self, states: Iterable[MarketState], *, horizons: Sequence[int] = (1, 5, 10)
    ) -> None:
        grouped: dict[str, list[MarketState]] = {}
        for state in states:
            grouped.setdefault(state.session_id or "unknown", []).append(state)
        for session_states in grouped.values():
            ordered = sorted(session_states, key=lambda item: item.timestamp_utc)
            for index, state in enumerate(ordered):
                for horizon in horizons:
                    if index + horizon < len(ordered):
                        destination = ordered[index + horizon]
                        key = (
                            session_states[0].session_id or "unknown",
                            state.timestamp_utc.astimezone(timezone.utc).isoformat(),
                            horizon,
                        )
                        if key in self._transition_seen:
                            continue
                        self._transition_seen.add(key)
                        self._transitions.setdefault((state.state_id, horizon), []).append(
                            destination.state_id
                        )

    def similar(
        self, state: MarketState, *, limit: int = 10, half_life_seconds: float = 86_400.0
    ) -> "SimilarityQueryResult":
        """Return deterministic continuous-vector neighbors with causal time cutoff."""
        query_time = state.timestamp_utc.astimezone(timezone.utc)
        query_vector = _state_vector(state)
        matches: list[SimilarityMatch] = []
        observations_by_key: dict[tuple[str, str, datetime], list[StateOutcomeObservation]] = {}
        for observation in self.observations:
            observations_by_key.setdefault(
                (observation.state_id, observation.session_id, observation.timestamp_utc), []
            ).append(observation)
        for key, vector in self._state_vectors.items():
            candidate = self._state_records[key]
            if candidate.timestamp_utc.astimezone(timezone.utc) > query_time:
                continue
            if (
                candidate.session_id == state.session_id
                and candidate.timestamp_utc >= state.timestamp_utc
            ):
                continue
            distance = _distance(query_vector, vector)
            age = max(
                0.0, (query_time - candidate.timestamp_utc.astimezone(timezone.utc)).total_seconds()
            )
            recency_weight = 0.5 ** (age / half_life_seconds) if half_life_seconds > 0 else 1.0
            for observation in observations_by_key.get(
                (candidate.state_id, candidate.session_id or "unknown", candidate.timestamp_utc), []
            ):
                matches.append(
                    SimilarityMatch(
                        candidate.state_id,
                        candidate.timestamp_utc,
                        observation.side,
                        observation.outcome,
                        distance,
                        recency_weight,
                        observation.gross_points,
                        observation.model_id,
                        observation.confidence,
                    )
                )
        matches.sort(
            key=lambda item: (item.distance, -item.recency_weight, item.timestamp_utc, item.side)
        )
        selected = tuple(matches[: max(0, limit)])
        return SimilarityQueryResult(
            state.state_id,
            len(matches),
            selected,
            _summarize_matches(matches, recent=False),
            _summarize_matches(matches, recent=True),
        )

    def transition_summaries(self) -> tuple[TransitionSummary, ...]:
        output = []
        for (source, horizon), destinations in sorted(self._transitions.items()):
            counts = {item: destinations.count(item) for item in sorted(set(destinations))}
            total = len(destinations)
            output.append(
                TransitionSummary(
                    source,
                    horizon,
                    total,
                    counts,
                    _transition_rate(self._state_by_id, source, destinations, "continuation"),
                    1.0
                    - _transition_rate(self._state_by_id, source, destinations, "continuation")
                    if total
                    else None,
                    _transition_rate(self._state_by_id, source, destinations, "reversal"),
                    _transition_rate(self._state_by_id, source, destinations, "balanced"),
                    _transition_rate(self._state_by_id, source, destinations, "expansion"),
                    _transition_rate(self._state_by_id, source, destinations, "compression"),
                )
            )
        return tuple(output)


@dataclass(frozen=True, slots=True)
class SimilarityMatch:
    state_id: str
    timestamp_utc: datetime
    side: str
    outcome: str
    distance: float
    recency_weight: float
    gross_points: float
    model_id: str | None
    confidence: float | None


@dataclass(frozen=True, slots=True)
class SimilarityQueryResult:
    query_state_id: str
    comparable_count: int
    matches: tuple[SimilarityMatch, ...]
    historical: dict[str, object]
    recent: dict[str, object]


@dataclass(frozen=True, slots=True)
class TransitionSummary:
    source_state_id: str
    horizon: int
    occurrence_count: int
    destination_counts: dict[str, int]
    continuation_rate: float | None
    change_rate: float | None
    reversal_rate: float | None = None
    balanced_rate: float | None = None
    expansion_rate: float | None = None
    compression_rate: float | None = None


_VECTOR_FIELDS = (
    "trend_strength",
    "price_velocity",
    "price_acceleration",
    "realized_volatility",
    "price_to_vwap",
    "ema_ordering",
    "relative_activity",
    "tick_imbalance",
    "micro_5s_range_change",
    "micro_5s_body",
    "micro_5s_close_location",
    "micro_5s_upper_wick",
    "micro_5s_lower_wick",
    "trend_persistence_10",
)


def _state_vector(state: MarketState) -> tuple[float, ...]:
    values = [state.features.get(name, 0.0) for name in _VECTOR_FIELDS]
    values.append({"EXPANDING": 1.0, "COMPRESSING": -1.0}.get(state.concepts.get("range"), 0.0))
    values.append({"TRENDING_UP": 1.0, "TRENDING_DOWN": -1.0}.get(state.concepts.get("trend"), 0.0))
    return tuple(float(value) if math.isfinite(float(value)) else 0.0 for value in values)


def _distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        return float("inf")
    return math.sqrt(
        sum(((a - b) / max(1.0, abs(a), abs(b))) ** 2 for a, b in zip(left, right)) / len(left)
    )


def _summarize_matches(matches: Iterable["SimilarityMatch"], *, recent: bool) -> dict[str, object]:
    rows = list(matches)
    if recent:
        rows = [row for row in rows if row.recency_weight >= 0.5]
    resolved = [row for row in rows if row.outcome in ("TP", "SL")]
    return {
        "sample_size": len(rows),
        "long_tp_before_sl_rate": _rate(rows, "LONG"),
        "short_tp_before_sl_rate": _rate(rows, "SHORT"),
        "expectancy": sum(row.gross_points for row in resolved) / len(resolved)
        if resolved
        else None,
        "confidence": sum(row.recency_weight for row in rows) / len(rows) if rows else None,
        "confidence_score": min(1.0, len(rows) / 10.0)
        * (sum(row.recency_weight for row in rows) / len(rows) if rows else 0.0),
        "outcome_distribution": {
            outcome: sum(row.outcome == outcome for row in rows)
            for outcome in ("TP", "SL", "AMBIGUOUS", "UNRESOLVED")
        },
    }


def _rate(rows: list["SimilarityMatch"], side: str) -> float | None:
    eligible = [row for row in rows if row.side == side and row.outcome in ("TP", "SL")]
    return sum(row.outcome == "TP" for row in eligible) / len(eligible) if eligible else None


_RECENT_WINDOW = timedelta(days=1)


def _expectancy(rows: list[StateOutcomeObservation]) -> float | None:
    resolved = [row for row in rows if row.outcome in ("TP", "SL", "AMBIGUOUS")]
    return sum(row.gross_points for row in resolved) / len(resolved) if resolved else None


def _confidence_score(rows: list[StateOutcomeObservation], latest: datetime | None) -> float | None:
    if not rows or latest is None:
        return None
    recency = sum(
        0.5 ** (max(0.0, (latest - row.timestamp_utc).total_seconds()) / 86_400.0)
        for row in rows
    ) / len(rows)
    return min(1.0, len(rows) / 10.0) * recency


def _transition_rate(
    records: dict[str, dict[str, str]], source: str, destinations: list[str], kind: str
) -> float | None:
    source_concepts = records.get(source)
    if source_concepts is None or not destinations:
        return None
    source_trend = source_concepts.get("trend")
    count = 0
    for destination_id in destinations:
        destination = records.get(destination_id)
        if destination is None:
            continue
        trend = destination.get("trend")
        if (
            kind == "continuation"
            and source_trend in ("TRENDING_UP", "TRENDING_DOWN")
            and trend == source_trend
        ):
            count += 1
        elif kind == "reversal" and source_trend == "TRENDING_UP" and trend == "TRENDING_DOWN":
            count += 1
        elif kind == "reversal" and source_trend == "TRENDING_DOWN" and trend == "TRENDING_UP":
            count += 1
        elif kind == "balanced" and trend == "BALANCED":
            count += 1
        elif kind == "expansion" and destination.get("range") == "EXPANDING":
            count += 1
        elif kind == "compression" and destination.get("range") == "COMPRESSING":
            count += 1
    return count / len(destinations)


def _record_for_state(
    records: Sequence[dict[str, object]], timestamp: datetime, session_id: str | None
) -> dict[str, object]:
    matches = []
    for record in records:
        try:
            record_time = datetime.fromisoformat(str(record["timestamp_utc"])).astimezone(
                timezone.utc
            )
        except (KeyError, TypeError, ValueError):
            continue
        if record_time != timestamp:
            continue
        record_session = record.get("session_id")
        if record_session is not None and record_session == session_id:
            matches.append(record)
        elif record_session is None:
            matches.append(record)
    return matches[0] if len(matches) == 1 else {}


def _label_points(label: OpportunityLabel) -> float:
    if label.outcome.value == "TP":
        return abs(label.target_price - label.entry_price)
    if label.outcome.value == "SL":
        return -abs(label.entry_price - label.stop_price)
    return 0.0


def _text(value: object) -> str | None:
    return str(value) if value is not None else None


def _number_or_none(value: object) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None
