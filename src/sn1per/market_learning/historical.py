"""Read-only construction of market memory from REAL experience streams."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..domain import MarketEvent
from ..labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from .diagnostic import diagnose_market_learning
from .memory import ExperienceMemory
from .state import MarketState, build_market_states


def diagnose_real_history(root: str | Path = "data/experience") -> dict[str, object]:
    """Build an in-memory report from all eligible REAL JSONL experience streams."""
    data_root = Path(root)
    events_by_session: dict[str, list[MarketEvent]] = defaultdict(list)
    labels_by_session: dict[str, list[OpportunityLabel]] = defaultdict(list)
    predictions_by_session: dict[str, list[dict[str, object]]] = defaultdict(list)
    decisions_by_session: dict[str, list[dict[str, object]]] = defaultdict(list)
    event_stats = Counter()
    label_stats = Counter()
    labels_found = 0
    predictions_found = 0
    decisions_found = 0
    events_found = 0

    for record, reason in _records(data_root / "market_events.jsonl"):
        if reason:
            event_stats[reason] += 1
            continue
        if record.get("origin") != "REAL":
            event_stats["non_real"] += 1
            continue
        timestamp = _timestamp(record)
        session = _session(record)
        if timestamp is None or session is None:
            event_stats["missing_identity"] += 1
            continue
        if timestamp.month == 1:
            event_stats["excluded_january_fixture"] += 1
            continue
        try:
            events_by_session[session].append(_event(record, timestamp, session))
            events_found += 1
        except (TypeError, ValueError):
            event_stats["invalid_contract"] += 1

    for record, reason in _records(data_root / "labels.jsonl"):
        if reason:
            label_stats[reason] += 1
            continue
        if record.get("origin") != "REAL":
            label_stats["non_real"] += 1
            continue
        timestamp = _timestamp(record)
        session = _session(record)
        if timestamp is None or session is None:
            label_stats["missing_identity"] += 1
            continue
        if timestamp.month == 1:
            label_stats["excluded_january_fixture"] += 1
            continue
        try:
            labels_by_session[session].append(_label(record, timestamp, session))
            labels_found += 1
        except (KeyError, TypeError, ValueError):
            label_stats["invalid_contract"] += 1

    for name in ("predictions", "decisions"):
        for record, reason in _records(data_root / f"{name}.jsonl"):
            if reason:
                event_stats[f"{name}:{reason}"] += 1
                continue
            if record.get("origin") != "REAL":
                continue
            timestamp = _timestamp(record)
            if timestamp is not None and timestamp.month != 1:
                session = _session(record)
                if session is not None:
                    target_by_session = (
                        predictions_by_session if name == "predictions" else decisions_by_session
                    )
                    target_by_session[session].append(record)
                    if name == "predictions":
                        predictions_found += 1
                    else:
                        decisions_found += 1

    memory = ExperienceMemory()
    state_count = 0
    warmup_state_count = 0
    state_examples: list[dict[str, object]] = []
    frequent_states: Counter[str] = Counter()
    concept_distributions: dict[str, Counter[str]] = {
        key: Counter() for key in ("direction", "trend", "range", "activity", "breakout", "failure")
    }
    latest_state: MarketState | None = None
    state_errors = 0
    linked = 0
    unmatched: list[dict[str, object]] = []
    for session in sorted(events_by_session):
        session_events = events_by_session.pop(session)
        ordered = tuple(sorted(session_events, key=lambda item: item.timestamp_utc))
        try:
            session_states = tuple(build_market_states(ordered))
        except (TypeError, ValueError):
            state_errors += 1
            continue
        state_count += len(session_states)
        warmup_state_count += sum(
            any(flag.startswith("warmup:") for flag in state.quality_flags)
            for state in session_states
        )
        frequent_states.update(state.state_id for state in session_states)
        if len(state_examples) < 3:
            state_examples.extend(
                state.to_dict() for state in session_states[: 3 - len(state_examples)]
            )
        for key in concept_distributions:
            concept_distributions[key].update(
                state.concepts.get(key, "UNKNOWN") for state in session_states
            )
        latest_state = session_states[-1] if session_states else latest_state
        linked_labels, session_unmatched = _eligible_labels(
            labels_by_session.pop(session, []), session_states, label_stats
        )
        unmatched.extend(session_unmatched)
        linked += memory.ingest(
            session_states,
            linked_labels,
            predictions=predictions_by_session.pop(session, []),
            decisions=decisions_by_session.pop(session, []),
        )
        del ordered, session_events, session_states

    for session, remaining in labels_by_session.items():
        for label in remaining:
            label_stats["no_event_session"] += 1
            unmatched.append(_unmatched(label, "no_event_session"))
    flattened_events: tuple[MarketEvent, ...] = ()
    report = diagnose_market_learning(
        flattened_events,
        memory_override=memory,
        state_rows=(latest_state,) if latest_state is not None else (),
        state_summary_limit=1000,
        state_count_override=state_count,
        state_coverage_override=100.0 if state_count else 0.0,
        warmup_state_count_override=warmup_state_count,
        frequent_states_override=frequent_states.most_common(10),
        state_examples_override=state_examples,
        concept_distributions_override={
            key: dict(value) for key, value in concept_distributions.items()
        },
        linked_outcomes_override=linked,
        event_count_override=events_found,
    )
    report.update(
        {
            "schema_version": "market-learning-historical-linkage-v1",
            "sessions_used": len(events_by_session),
            "event_sessions": len(events_by_session),
            "events_processed": events_found,
            "labels_found": labels_found,
            "predictions_found": predictions_found,
            "decisions_found": decisions_found,
            "linked_experiences": linked,
            "unmatched_records": unmatched,
            "stream_exclusions": {
                "events": dict(event_stats),
                "labels": dict(label_stats),
                "state_build_errors": state_errors,
            },
        }
    )
    report["state_count"] = state_count
    report["state_coverage_percent"] = 100.0 if state_count else 0.0
    report["valid_experiences"] = memory.observation_count
    report["coverage_state_to_outcome_percent"] = (
        100.0 * linked / (linked + len(unmatched)) if linked + len(unmatched) else 0.0
    )
    return report


def _records(path: Path) -> Iterable[tuple[dict[str, object], str | None]]:
    try:
        handle = path.open(encoding="utf-8")
    except OSError:
        yield {}, "missing_stream"
        return
    with handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("record is not an object")
                yield record, None
            except (json.JSONDecodeError, ValueError):
                yield {}, "corrupt_line"


def _timestamp(record: dict[str, object]) -> datetime | None:
    try:
        timestamp = datetime.fromisoformat(str(record["timestamp_utc"]))
        return timestamp.astimezone(timezone.utc) if timestamp.tzinfo else None
    except (KeyError, TypeError, ValueError):
        return None


def _session(record: dict[str, object]) -> str | None:
    value = record.get("session_id")
    return str(value) if value else None


def _event(record: dict[str, object], timestamp: datetime, session: str) -> MarketEvent:
    return MarketEvent(
        timestamp,
        float(record["bid"]),
        float(record["ask"]),
        float(record["last"]),
        float(record.get("volume", 0)),
        frozenset(record.get("flags", [])),
        int(record["source_sequence"]),
        str(record.get("symbol")) if record.get("symbol") is not None else None,
        session_id=session,
    )


def _label(record: dict[str, object], timestamp: datetime, session: str) -> OpportunityLabel:
    outcome_time = record.get("outcome_timestamp_utc")
    return OpportunityLabel(
        str(record.get("label_schema_version", "labels-v0")),
        timestamp,
        LabelSide(str(record["side"])),
        float(record["entry_price"]),
        float(record["target_price"]),
        float(record["stop_price"]),
        LabelOutcome(str(record["outcome"])),
        datetime.fromisoformat(str(outcome_time)).astimezone(timezone.utc)
        if outcome_time
        else None,
        float(record["time_to_outcome_seconds"])
        if record.get("time_to_outcome_seconds") is not None
        else None,
        int(record["source_sequence"]) if record.get("source_sequence") is not None else None,
        str(record.get("symbol_context")) if record.get("symbol_context") else None,
        session,
    )


def _eligible_labels(
    labels: Iterable[OpportunityLabel],
    states: Iterable[MarketState],
    stats: Counter,
) -> tuple[list[OpportunityLabel], list[dict[str, object]]]:
    state_keys: dict[tuple[str, datetime], int] = Counter()
    for state in states:
        state_keys[(state.session_id or "", state.timestamp_utc)] += 1
    eligible = []
    unmatched = []
    for label in labels:
        key = (label.session_id or "", label.timestamp_utc.astimezone(timezone.utc))
        count = state_keys.get(key, 0)
        if count == 1 and (
            label.outcome_timestamp_utc is None
            or label.outcome_timestamp_utc.astimezone(timezone.utc) > key[1]
        ):
            eligible.append(label)
            continue
        reason = "no_exact_state" if count == 0 else "ambiguous_state"
        if (
            label.outcome_timestamp_utc is not None
            and label.outcome_timestamp_utc <= label.timestamp_utc
        ):
            reason = "non_causal_outcome"
        stats[reason] += 1
        unmatched.append(
            {
                "timestamp_utc": label.timestamp_utc.isoformat(),
                "session_id": label.session_id,
                "side": label.side.value,
                "outcome": label.outcome.value,
                "reason": reason,
            }
        )
    return eligible, unmatched


def _unmatched(label: OpportunityLabel, reason: str) -> dict[str, object]:
    return {
        "timestamp_utc": label.timestamp_utc.isoformat(),
        "session_id": label.session_id,
        "side": label.side.value,
        "outcome": label.outcome.value,
        "reason": reason,
    }
