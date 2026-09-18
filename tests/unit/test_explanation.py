import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from sn1per.domain import (
    Decision,
    DecisionSide,
    ExplanationChannel,
    ExplanationContribution,
    ExplanationFeatureGroup,
    ExplanationSnapshot,
    FeatureSnapshot,
    Prediction,
    SemanticDirection,
    SemanticGraphNodeType,
    explanation_feature_group,
)
from sn1per.experience import ExperienceStore
from sn1per.features.schema import FEATURE_NAMES, V1_FEATURE_NAMES


def _snapshot() -> FeatureSnapshot:
    return FeatureSnapshot(
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        "features-v1",
        {
            "ema_ordering": 1.0,
            "momentum_5_norm": 0.5,
            "price_to_vwap_norm": -0.2,
            "candle_direction": 1.0,
            "realized_volatility_10": 0.1,
            "spread_norm": 0.05,
            "volume_relative_20": 1.2,
            "normalized_session_progress": 0.4,
        },
        {"liquidity_activity_regime": "ACTIVE"},
    )


def test_explanation_snapshot_is_deterministic_and_lossless() -> None:
    prediction = Prediction(_snapshot().timestamp_utc, 0.72, 0.31, "model-1", "features-v1")
    decision = Decision(prediction.timestamp_utc, DecisionSide.LONG, prediction.p_long)
    first = ExplanationSnapshot.from_prediction(_snapshot(), prediction, decision)
    second = ExplanationSnapshot.from_prediction(_snapshot(), prediction, decision)

    assert first == second
    assert first.prediction_id.startswith("pred-")
    assert {feature.semantic_group.value for feature in first.features} == {
        "Trend",
        "Momentum",
        "VWAP",
        "Candle Structure",
        "Volatility",
        "Liquidity",
        "Microstructure",
        "Session Context",
    }
    assert ExplanationSnapshot.from_dict(json.loads(json.dumps(first.to_dict()))) == first
    assert first.long_explanation is None
    assert first.short_explanation is None


def test_explanation_channels_are_separate_and_nullable() -> None:
    snapshot = ExplanationSnapshot.from_prediction(
        _snapshot(),
        Prediction(_snapshot().timestamp_utc, 0.4, 0.6, "model-1", "features-v1"),
        Decision(_snapshot().timestamp_utc, DecisionSide.SHORT, 0.6),
    )
    channel = ExplanationChannel()
    assert channel.base_contribution is None
    assert channel.contributions == ()
    enriched = replace(snapshot, long_explanation=channel)
    assert enriched.long_explanation is channel and enriched.short_explanation is None


def test_explanation_snapshot_is_appended_without_breaking_old_records(tmp_path) -> None:
    store = ExperienceStore(tmp_path, session_id="session", origin="REAL", load_existing=False)
    prediction = Prediction(_snapshot().timestamp_utc, 0.7, 0.2, "model-1", "features-v1")
    decision = Decision(prediction.timestamp_utc, DecisionSide.LONG, 0.7)
    store.record_explanation_snapshot(
        ExplanationSnapshot.from_prediction(_snapshot(), prediction, decision)
    )

    record = store.read_records("explanations")[0]
    assert ExplanationSnapshot.from_dict(record).prediction_id == record["prediction_id"]
    assert store.read_records("predictions") == ()


def test_all_current_feature_schemas_have_one_stable_group() -> None:
    for name in (*FEATURE_NAMES, *V1_FEATURE_NAMES):
        assert explanation_feature_group(name) is not ExplanationFeatureGroup.OTHER
    assert explanation_feature_group("future_feature") is ExplanationFeatureGroup.OTHER


def test_semantic_groups_signals_graph_and_roundtrip() -> None:
    snapshot = _snapshot()
    names = ("ema_ordering", "momentum_5_norm", "price_to_vwap_norm", "candle_direction")
    channel = ExplanationChannel(
        base_contribution=-0.1,
        contributions=tuple(
            ExplanationContribution(
                name,
                value,
                abs(value),
                explanation_feature_group(name),
            )
            for name, value in zip(names, (0.4, -0.2, 0.1, 0.3), strict=True)
        ),
    )
    short_channel = replace(
        channel,
        contributions=tuple(
            replace(item, contribution=-float(item.contribution))
            for item in channel.contributions
        ),
    )
    prediction = Prediction(snapshot.timestamp_utc, 0.7, 0.3, "model-1", "features-v1")
    decision = Decision(snapshot.timestamp_utc, DecisionSide.LONG, 0.7)
    explanation = ExplanationSnapshot.from_prediction(
        snapshot,
        prediction,
        decision,
        long_explanation=channel,
        short_explanation=short_channel,
    )

    assert explanation.grouped_long_contributions is not None
    trend = next(
        item
        for item in explanation.grouped_long_contributions
        if item.semantic_group is ExplanationFeatureGroup.TREND
    )
    assert trend.signed_contribution == 0.4
    assert trend.direction is SemanticDirection.SUPPORTS
    assert sum(
        item.share_of_total_absolute for item in explanation.grouped_long_contributions
    ) == pytest.approx(1.0)
    assert explanation.grouped_long_contributions != explanation.grouped_short_contributions
    short_trend = next(
        item
        for item in explanation.grouped_short_contributions
        if item.semantic_group is ExplanationFeatureGroup.TREND
    )
    assert short_trend.signed_contribution == -0.4
    assert {signal.name for signal in explanation.semantic_signals} == {
        "Trend strength", "Momentum pressure", "VWAP pressure", "Reversal pressure",
        "Candle structure", "Volatility state", "Liquidity quality",
        "Microstructure pressure", "Session context",
    }
    assert any(
        node.node_type is SemanticGraphNodeType.CONTRIBUTION
        for node in explanation.graph_nodes
    )
    assert any(edge.relation == "supports_output" for edge in explanation.graph_edges)
    assert ExplanationSnapshot.from_dict(explanation.to_dict()) == explanation
