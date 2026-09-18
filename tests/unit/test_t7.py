from datetime import datetime, timedelta, timezone
from pathlib import Path

from typer.testing import CliRunner

from sn1per.cli import app
from sn1per.config import ExplorationConfig, StrategyConfig
from sn1per.domain import DecisionSide, MarketEvent, Prediction
from sn1per.execution import SimulatedExecution, TradeOutcome
from sn1per.market.recorder import TickRecorder
from sn1per.replay import replay_trading
from sn1per.strategy import Strategy

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _event(index: int, bid: float, ask: float) -> MarketEvent:
    return MarketEvent(
        timestamp_utc=START + timedelta(seconds=index),
        bid=bid,
        ask=ask,
        last=(bid + ask) / 2,
        volume=10,
        source_sequence=index,
        symbol_context="WING27",
    )


def _prediction(side: DecisionSide, timestamp: datetime = START) -> Prediction:
    return Prediction(
        timestamp_utc=timestamp,
        p_long=0.80 if side is DecisionSide.LONG else 0.20,
        p_short=0.80 if side is DecisionSide.SHORT else 0.20,
        model_id="fixture-model",
        feature_schema_version="features-v0",
    )


def test_strategy_threshold_and_tie_policy() -> None:
    strategy = Strategy(long_threshold=0.60, short_threshold=0.60)
    assert strategy.decide(_prediction(DecisionSide.LONG)).side is DecisionSide.LONG
    assert strategy.decide(_prediction(DecisionSide.SHORT)).side is DecisionSide.SHORT
    assert strategy.decide(
        Prediction(START, 0.60, 0.60, "m", "features-v0")
    ).side is DecisionSide.NONE
    assert strategy.decide(
        Prediction(START, 0.59, 0.90, "m", "features-v0")
    ).side is DecisionSide.SHORT
    assert strategy.decide(
        Prediction(START, 0.59, 0.58, "m", "features-v0")
    ).side is DecisionSide.NONE


def test_exploratory_thresholds_apply_only_to_exploratory_models() -> None:
    standard = Strategy.for_model(
        StrategyConfig(),
        ExplorationConfig(
            long_threshold=0.38, short_threshold=0.32, long_edge=0.10, short_edge=0.10
        ),
        model_maturity="MATURE",
    )
    exploratory = Strategy.for_model(
        StrategyConfig(),
        ExplorationConfig(
            long_threshold=0.38, short_threshold=0.32, long_edge=0.10, short_edge=0.10
        ),
        model_maturity="EXPLORATORY",
    )
    prediction = Prediction(START, 0.40, 0.20, "m", "features-v0")
    assert standard.decide(prediction).side is DecisionSide.NONE
    assert exploratory.decide(prediction).side is DecisionSide.LONG
    assert (
        exploratory.decide(Prediction(START, 0.40, 0.35, "m", "features-v0")).side
        is DecisionSide.NONE
    )


def test_simulated_execution_uses_quote_side_and_subsequent_events() -> None:
    cases = (
        (DecisionSide.LONG, (100, 101), (151, 152), TradeOutcome.TP),
        (DecisionSide.LONG, (100, 101), (50, 51), TradeOutcome.SL),
        (DecisionSide.SHORT, (100, 101), (49, 50), TradeOutcome.TP),
        (DecisionSide.SHORT, (100, 101), (125, 126), TradeOutcome.SL),
    )
    for side, entry_quote, exit_quote, expected in cases:
        execution = SimulatedExecution()
        execution.enter(_event(0, *entry_quote), side)
        assert execution.trades[0].outcome is TradeOutcome.UNRESOLVED
        execution.process_event(_event(1, *exit_quote))
        assert execution.trades[0].outcome is expected


def test_simulated_execution_prevents_overlapping_entries() -> None:
    execution = SimulatedExecution()
    first = execution.enter(_event(0, 100, 101), DecisionSide.LONG)
    second = execution.enter(_event(1, 100, 101), DecisionSide.SHORT)
    assert first is not None
    assert second is None
    assert len(execution.trades) == 1


class _ReplayPredictor:
    model_id = "fixture-model"

    def predict(self, snapshot):
        if snapshot.timestamp_utc == START:
            return _prediction(DecisionSide.LONG, snapshot.timestamp_utc)
        return _prediction(DecisionSide.NONE, snapshot.timestamp_utc)


def test_replay_trading_is_deterministic_and_reports_metrics(tmp_path: Path) -> None:
    path = TickRecorder(tmp_path).record(
        [
            _event(0, 100, 101),
            _event(1, 100, 101),
            _event(2, 151, 152),
            _event(3, 151, 152),
        ],
        symbol="WING27",
        session_id="t7-fixture",
    ).path
    first = replay_trading(
        str(path), _ReplayPredictor(), Strategy(0.60, 0.60), SimulatedExecution(), speed="MAX"
    )
    second = replay_trading(
        str(path), _ReplayPredictor(), Strategy(0.60, 0.60), SimulatedExecution(), speed="MAX"
    )
    assert first.decisions == second.decisions
    assert first.trades == second.trades
    assert first.metrics == second.metrics
    assert first.metrics["trades"] == 1
    assert first.metrics["wins"] == 1
    assert first.metrics["gross_points"] == 50


def test_replay_trading_cli_requires_a_local_model_bundle(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["replay-trading", str(tmp_path / "session"), str(tmp_path / "model")]
    )
    assert result.exit_code == 2
    assert "replay trading error" in result.stderr
