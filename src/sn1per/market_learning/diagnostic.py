"""Offline diagnostics for persisted market states and linked outcomes."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

from ..domain import MarketEvent
from ..labels.contracts import OpportunityLabel
from ..market.source import recorded_events
from .memory import ExperienceMemory, StateOutcomeObservation
from .state import MarketState, build_market_states


def diagnose_market_learning(
    events: Iterable[MarketEvent],
    labels: Iterable[OpportunityLabel] = (),
    observations: Iterable[StateOutcomeObservation] = (),
    *,
    predictions: Iterable[dict[str, object]] = (),
    decisions: Iterable[dict[str, object]] = (),
    origin: str = "REAL",
    state_rows: Iterable[MarketState] | None = None,
    state_summary_limit: int | None = None,
    memory_override: ExperienceMemory | None = None,
    state_count_override: int | None = None,
    state_coverage_override: float | None = None,
    warmup_state_count_override: int | None = None,
    frequent_states_override: object = None,
    state_examples_override: object = None,
    concept_distributions_override: object = None,
    linked_outcomes_override: int | None = None,
    event_count_override: int | None = None,
) -> dict[str, object]:
    event_tuple = tuple(events)
    states = tuple(state_rows) if state_rows is not None else build_market_states(event_tuple)
    label_tuple = tuple(labels)
    memory = memory_override or ExperienceMemory()
    if memory_override is None:
        for observation in observations:
            memory.observe(observation)
        linked = memory.ingest(
            states,
            label_tuple,
            predictions=predictions,
            decisions=decisions,
            origin=origin,
        )
        memory.record_transitions(states)
    else:
        linked = (
            memory.observation_count
            if linked_outcomes_override is None
            else linked_outcomes_override
        )
    state_count = len(states) if state_count_override is None else state_count_override
    return {
        "schema_version": "market-learning-v2",
        "memory_schema_version": memory.schema_version,
        "state_schema_version": states[0].schema_version if states else "market-state-v1",
        "event_count": len(event_tuple) if event_count_override is None else event_count_override,
        "state_count": state_count,
        "state_coverage_percent": state_coverage_override
        if state_coverage_override is not None
        else (
            100.0
            * sum(
                bool(state.scales)
                and not any(flag.startswith("missing:") for flag in state.quality_flags)
                for state in states
            )
            / len(states)
            if states
            else 0.0
        ),
        "warmup_state_count": warmup_state_count_override
        if warmup_state_count_override is not None
        else sum(
            any(flag.startswith("warmup:") for flag in state.quality_flags) for state in states
        ),
        "frequent_states": frequent_states_override
        if frequent_states_override is not None
        else Counter(state.state_id for state in states).most_common(10),
        "state_examples": state_examples_override
        if state_examples_override is not None
        else [state.to_dict() for state in states[:3]],
        "concept_distributions": concept_distributions_override
        if concept_distributions_override is not None
        else {
            key: dict(Counter(state.concepts.get(key, "UNKNOWN") for state in states))
            for key in ("direction", "trend", "range", "activity", "breakout", "failure")
        },
        "linked_outcomes": linked,
        "valid_experiences": memory.observation_count,
        "coverage_state_to_outcome_percent": (
            100.0 * linked / len(label_tuple) if label_tuple else 0.0
        ),
        "session_coverage": {
            session: {
                "state_count": sum(state.session_id == session for state in states),
                "valid_experience_count": sum(
                    item.session_id == session for item in memory.observations
                ),
                "coverage_percent": (
                    100.0
                    * sum(item.session_id == session for item in memory.observations)
                    / sum(state.session_id == session for state in states)
                    if any(state.session_id == session for state in states)
                    else 0.0
                ),
            }
            for session in sorted(
                {state.session_id for state in states}
                | {item.session_id for item in memory.observations}
            )
        },
        "outcome_distribution_by_side": {
            side: {
                outcome: sum(
                    item.side == side and item.outcome == outcome for item in memory.observations
                )
                for outcome in ("TP", "SL", "AMBIGUOUS", "UNRESOLVED")
            }
            for side in ("LONG", "SHORT")
        },
        "confidence_distribution": {
            band: sum(
                item.confidence is not None and _confidence_band(item.confidence) == band
                for item in memory.observations
            )
            for band in ("LOW", "MEDIUM", "HIGH")
        },
        "best_contexts": _rank_contexts(memory, reverse=True),
        "worst_contexts": _rank_contexts(memory, reverse=False),
        "model_performance_by_state": _model_performance(memory),
        "outcomes_by_state": [
            summary.__dict__
            if hasattr(summary, "__dict__")
            else {
                "state_id": summary.state_id,
                "occurrence_count": summary.occurrence_count,
                "long_tp_before_sl_rate": summary.long_tp_before_sl_rate,
                "short_tp_before_sl_rate": summary.short_tp_before_sl_rate,
                "expectancy": summary.expectancy,
                "confidence": summary.confidence,
                "outcome_distribution": summary.outcome_distribution,
                "sessions": summary.sessions,
                "recent_occurrence_count": summary.recent_occurrence_count,
                "recent_expectancy": summary.recent_expectancy,
                "confidence_score": summary.confidence_score,
            }
            for summary in memory.summaries()[:state_summary_limit]
            if state_summary_limit is not None
        ]
        + [
            summary.__dict__
            if hasattr(summary, "__dict__")
            else {
                "state_id": summary.state_id,
                "occurrence_count": summary.occurrence_count,
                "long_tp_before_sl_rate": summary.long_tp_before_sl_rate,
                "short_tp_before_sl_rate": summary.short_tp_before_sl_rate,
                "expectancy": summary.expectancy,
                "confidence": summary.confidence,
                "outcome_distribution": summary.outcome_distribution,
                "sessions": summary.sessions,
                "recent_occurrence_count": summary.recent_occurrence_count,
                "recent_expectancy": summary.recent_expectancy,
                "confidence_score": summary.confidence_score,
            }
            for summary in memory.summaries()
            if state_summary_limit is None
        ],
        "similarity_examples": _similarity_examples(memory, states),
        "transitions": [
            {
                "source_state_id": item.source_state_id,
                "horizon": item.horizon,
                "occurrence_count": item.occurrence_count,
                "destination_counts": item.destination_counts,
                "continuation_rate": item.continuation_rate,
                "change_rate": item.change_rate,
                "reversal_rate": item.reversal_rate,
                "balanced_rate": item.balanced_rate,
                "expansion_rate": item.expansion_rate,
                "compression_rate": item.compression_rate,
            }
            for item in memory.transition_summaries()[:20]
        ],
    }


def _confidence_band(value: float) -> str:
    return "LOW" if value < 0.5 else "MEDIUM" if value < 0.75 else "HIGH"


def _rank_contexts(memory: ExperienceMemory, *, reverse: bool) -> list[dict[str, object]]:
    rows = [
        {
            "state_id": summary.state_id,
            "sample_size": summary.occurrence_count,
            "expectancy": summary.expectancy,
            "long_tp_before_sl_rate": summary.long_tp_before_sl_rate,
            "short_tp_before_sl_rate": summary.short_tp_before_sl_rate,
        }
        for summary in memory.summaries()
        if summary.expectancy is not None
    ]
    return sorted(
        rows, key=lambda item: (float(item["expectancy"]), str(item["state_id"])), reverse=reverse
    )[:10]


def _similarity_examples(
    memory: ExperienceMemory, states: tuple[MarketState, ...]
) -> list[dict[str, object]]:
    if not states:
        return []
    query = memory.similar(states[-1], limit=3)
    return [
        {
            "state_id": item.state_id,
            "side": item.side,
            "outcome": item.outcome,
            "distance": item.distance,
            "similarity": max(0.0, 1.0 - item.distance),
            "confidence": item.confidence,
        }
        for item in query.matches
    ]


def _model_performance(memory: ExperienceMemory) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[StateOutcomeObservation]] = {}
    for observation in memory.observations:
        if observation.model_id:
            grouped.setdefault((observation.state_id, observation.model_id), []).append(observation)
    result = []
    for (state_id, model_id), rows in sorted(grouped.items()):
        final = [row for row in rows if row.outcome in ("TP", "SL")]
        result.append(
            {
                "state_id": state_id,
                "model_id": model_id,
                "sample_size": len(rows),
                "resolved_count": len(final),
                "hits": sum(row.outcome == "TP" for row in final),
                "errors": sum(row.outcome == "SL" for row in final),
                "hit_rate": sum(row.outcome == "TP" for row in final) / len(final)
                if final
                else None,
            }
        )
    return result


def diagnose_recorded_session(
    path: str | Path,
    labels: Iterable[OpportunityLabel] = (),
    *,
    predictions: Iterable[dict[str, object]] = (),
    decisions: Iterable[dict[str, object]] = (),
) -> dict[str, object]:
    """Read raw Parquet and derive a non-mutating market-learning report."""
    return diagnose_market_learning(
        recorded_events(path), labels, predictions=predictions, decisions=decisions
    )
