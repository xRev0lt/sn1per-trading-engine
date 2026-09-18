from datetime import datetime, timedelta, timezone

from sn1per.domain import MarketEvent
from sn1per.labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from sn1per.market_learning import (
    ExperienceMemory,
    StateOutcomeObservation,
    build_market_states,
    diagnose_market_learning,
)

START = datetime(2026, 9, 3, 12, tzinfo=timezone.utc)


def events(prices: list[float]) -> tuple[MarketEvent, ...]:
    return tuple(
        MarketEvent(
            START + timedelta(seconds=index * 6),
            price,
            price + 1,
            price,
            volume=10,
            source_sequence=index,
            symbol_context="WINV26",
            session_id="market-session",
        )
        for index, price in enumerate(prices)
    )


def test_market_state_is_causal_and_has_explicit_partial_bars() -> None:
    source = events([100, 101, 102])
    first = build_market_states(source[:1])[0]
    later = build_market_states(source)[0]

    assert first.features["micro_5s_partial"] == 1.0
    assert first.timestamp_utc == START
    assert first.state_id == later.state_id
    assert first.scales
    assert all(not bar.complete for bar in first.scales)


def test_market_state_detects_causal_multiscale_breakout_and_is_deterministic() -> None:
    source = events([100, 100, 100, 110])
    first_run = build_market_states(source)
    second_run = build_market_states(source)

    assert first_run == second_run
    assert first_run[-1].features["micro_5s_breakout"] == 1.0
    assert first_run[-1].features["m1_partial"] == 1.0
    assert first_run[-1].concepts["breakout"] == "BREAKOUT"
    assert any(bar.complete for bar in first_run[-1].scales)


def test_experience_memory_deduplicates_and_aggregates_directional_outcomes() -> None:
    memory = ExperienceMemory()
    observation = StateOutcomeObservation("state-a", START, "session-a", "LONG", "TP", 50)
    memory.observe(observation)
    memory.observe(observation)
    memory.observe(
        StateOutcomeObservation(
            "state-a", START + timedelta(minutes=1), "session-a", "LONG", "SL", -25
        )
    )
    memory.observe(
        StateOutcomeObservation(
            "state-a", START + timedelta(minutes=2), "session-b", "SHORT", "TP", 40
        )
    )

    summary = memory.summaries()[0]
    assert memory.observation_count == 3
    assert summary.occurrence_count == 3
    assert summary.long_tp_before_sl_rate == 0.5
    assert summary.short_tp_before_sl_rate == 1.0
    assert summary.outcome_distribution == {"TP": 2, "SL": 1, "AMBIGUOUS": 0, "UNRESOLVED": 0}


def test_diagnostic_links_outcome_to_state_without_using_outcome_in_state() -> None:
    source = events([100, 101, 102])
    label = OpportunityLabel(
        "labels-v0",
        source[1].timestamp_utc,
        LabelSide.LONG,
        101,
        151,
        76,
        LabelOutcome.TP,
        source[2].timestamp_utc,
        6,
        1,
        "WINV26",
        "market-session",
    )

    without = diagnose_market_learning(source)
    with_outcome = diagnose_market_learning(source, [label])

    assert without["state_count"] == with_outcome["state_count"] == 3
    assert without["frequent_states"] == with_outcome["frequent_states"]
    assert with_outcome["linked_outcomes"] == 1
    assert with_outcome["outcomes_by_state"]

    model_report = diagnose_market_learning(
        source,
        observations=[
            StateOutcomeObservation(
                without["frequent_states"][0][0],
                START,
                "market-session",
                "LONG",
                "SL",
                -25,
                model_id="model-v1",
            )
        ],
    )
    assert model_report["model_performance_by_state"][0]["errors"] == 1


def test_diagnostic_reports_coverage_confidence_model_and_transitions() -> None:
    source = events([100, 101, 102, 103, 104, 105])
    label = OpportunityLabel(
        "labels-v0",
        source[1].timestamp_utc,
        LabelSide.LONG,
        101,
        111,
        96,
        LabelOutcome.TP,
        source[2].timestamp_utc,
        6,
        1,
        "WINV26",
        "market-session",
    )
    report = diagnose_market_learning(
        source,
        [label],
        predictions=[
            {
                "timestamp_utc": source[1].timestamp_utc.isoformat(),
                "model_id": "model-v2",
                "confidence": 0.9,
                "p_long": 0.9,
                "p_short": 0.1,
            }
        ],
    )

    assert report["valid_experiences"] == 1
    assert report["session_coverage"]["market-session"]["valid_experience_count"] == 1
    assert report["model_performance_by_state"][0]["model_id"] == "model-v2"
    assert report["transitions"]
