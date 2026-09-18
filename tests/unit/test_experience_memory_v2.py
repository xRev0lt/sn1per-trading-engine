from datetime import datetime, timedelta, timezone

from sn1per.domain import MarketEvent
from sn1per.labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from sn1per.market_learning import ExperienceMemory, StateOutcomeObservation, build_market_states

START = datetime(2026, 9, 3, 12, tzinfo=timezone.utc)


def make_events(count: int = 12, session: str = "session-a") -> tuple[MarketEvent, ...]:
    return tuple(
        MarketEvent(
            START + timedelta(seconds=index * 6),
            100 + index,
            101 + index,
            100 + index,
            volume=10,
            source_sequence=index,
            symbol_context="WINV26",
            session_id=session,
        )
        for index in range(count)
    )


def label(event: MarketEvent, outcome: LabelOutcome, side: LabelSide) -> OpportunityLabel:
    return OpportunityLabel(
        "labels-v0",
        event.timestamp_utc,
        side,
        100,
        110,
        95,
        outcome,
        event.timestamp_utc + timedelta(seconds=6),
        6,
        event.source_sequence,
        event.symbol_context,
        event.session_id,
    )


def test_ingest_links_only_causal_outcomes_and_keeps_long_short_separate() -> None:
    states = build_market_states(make_events())
    memory = ExperienceMemory()
    labels = (
        label(make_events()[0], LabelOutcome.TP, LabelSide.LONG),
        label(make_events()[0], LabelOutcome.SL, LabelSide.SHORT),
        label(make_events()[1], LabelOutcome.AMBIGUOUS, LabelSide.LONG),
        label(make_events()[2], LabelOutcome.UNRESOLVED, LabelSide.SHORT),
    )

    assert memory.ingest(states, labels) == 4
    summary = {item.state_id: item for item in memory.summaries()}[states[0].state_id]
    assert summary.long_tp_before_sl_rate == 1.0
    assert summary.short_tp_before_sl_rate == 0.0
    assert summary.outcome_distribution == {"TP": 1, "SL": 1, "AMBIGUOUS": 0, "UNRESOLVED": 0}
    assert memory.observation_count == 4


def test_similarity_is_deterministic_recency_weighted_and_excludes_future_states() -> None:
    first = build_market_states(make_events(6, "first"))
    second_events = tuple(
        event.__class__(
            event.timestamp_utc + timedelta(days=1),
            event.bid,
            event.ask,
            event.last,
            event.volume,
            event.flags,
            event.source_sequence,
            event.symbol_context,
            session_id="second",
        )
        for event in make_events(6, "second")
    )
    second = build_market_states(second_events)
    memory = ExperienceMemory()
    memory.ingest(first, [label(make_events()[0], LabelOutcome.TP, LabelSide.LONG)])
    memory.ingest(second, [label(second_events[0], LabelOutcome.SL, LabelSide.LONG)])

    query = memory.similar(second[-1], limit=10, half_life_seconds=60)
    repeat = memory.similar(second[-1], limit=10, half_life_seconds=60)

    assert query == repeat
    assert query.comparable_count >= 1
    assert query.matches[0].distance >= 0
    assert query.recent["sample_size"] <= query.historical["sample_size"]
    assert all(match.timestamp_utc <= second[-1].timestamp_utc for match in query.matches)

    future_memory = ExperienceMemory()
    future_memory.ingest(second, [label(second_events[-1], LabelOutcome.TP, LabelSide.LONG)])
    assert future_memory.similar(first[-1]).comparable_count == 0


def test_transition_horizons_are_session_isolated_and_deduplicated() -> None:
    first = build_market_states(make_events(12, "first"))
    second = build_market_states(make_events(12, "second"))
    memory = ExperienceMemory()

    memory.ingest(first)
    memory.ingest(first)
    memory.ingest(second)
    summaries = memory.transition_summaries()

    horizon_one = [item for item in summaries if item.horizon == 1]
    horizon_five = [item for item in summaries if item.horizon == 5]
    assert horizon_one
    assert horizon_five
    assert sum(item.occurrence_count for item in horizon_one) == 22
    assert all(item.continuation_rate is not None for item in horizon_one)


def test_observation_updates_replace_unresolved_without_duplication() -> None:
    memory = ExperienceMemory()
    unresolved = StateOutcomeObservation("state", START, "session", "LONG", "UNRESOLVED")
    resolved = StateOutcomeObservation("state", START, "session", "LONG", "TP", 10)

    memory.observe(unresolved)
    memory.observe(resolved)

    assert memory.observation_count == 1
    assert memory.summaries()[0].outcome_distribution["TP"] == 1
    assert memory.summaries()[0].outcome_distribution["UNRESOLVED"] == 0
