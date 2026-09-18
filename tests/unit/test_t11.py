from datetime import datetime, timezone

from sn1per.context import PatternExperienceAggregator, build_context_graph
from sn1per.domain import Decision, DecisionSide, FeatureSnapshot, Prediction
from sn1per.features import FEATURE_SCHEMA_VERSION


def _snapshot() -> FeatureSnapshot:
    return FeatureSnapshot(
        datetime(2026, 1, 1, tzinfo=timezone.utc), FEATURE_SCHEMA_VERSION,
        {"return_1": 0.1, "session_vwap": 100.0, "ema_9": 101.0, "volume_current": 4.0},
    )


def test_context_graph_is_deterministic_and_semantically_grouped() -> None:
    first = build_context_graph(_snapshot(), "session-a")
    second = build_context_graph(_snapshot(), "session-a")
    assert first == second
    assert {node.group.value for node in first.nodes} == {
        "price", "vwap", "ema_structure", "volume", "time_session"
    }
    enriched = first.with_prediction(
        Prediction(first.timestamp_utc, 0.8, 0.2, "m", "features-v0")
    ).with_decision(
        Decision(first.timestamp_utc, DecisionSide.LONG, 0.8)
    )
    assert {node.group.value for node in enriched.nodes} >= {"prediction", "decision"}
    assert enriched.to_dict()["schema_version"] == "context-v0"


def test_pattern_experience_aggregates_and_deduplicates_replays() -> None:
    graph = build_context_graph(_snapshot(), "session-a")
    other = build_context_graph(_snapshot(), "session-b")
    aggregator = PatternExperienceAggregator()
    for session, current in (("session-a", graph), ("session-a", graph), ("session-b", other)):
        aggregator.observe(
            current,
            session_id=session,
            model_id="model-1",
            side="LONG",
            outcome="TP",
            gross_points=50,
        )
    summary = aggregator.summaries()[0]
    assert summary.occurrence_count == 2
    assert summary.wins == 2
    assert summary.expectancy == 50
    assert summary.sessions == ("session-a", "session-b")
