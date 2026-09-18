"""Shared replay pipeline from causal features through simulated trades."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..domain import Decision, DecisionSide, FeatureSnapshot, Prediction
from ..execution import SimulatedExecution, SimulatedTrade
from ..strategy import OpportunityLifecycle, Strategy
from .runner import replay_session


class ReplayPredictor(Protocol):
    def predict(self, snapshot: FeatureSnapshot) -> Prediction: ...


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    prediction: Prediction
    decision: Decision
    entry_blocked: bool
    lifecycle: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class ReplayTradingResult:
    path: Any
    speed: str
    decisions: tuple[DecisionRecord, ...]
    trades: tuple[SimulatedTrade, ...]
    metrics: dict[str, Any]


def _metrics(
    records: tuple[DecisionRecord, ...],
    trades: tuple[SimulatedTrade, ...],
    prediction_skipped: int,
) -> dict[str, Any]:
    wins = sum(trade.outcome.value == "TP" for trade in trades)
    losses = sum(trade.outcome.value == "SL" for trade in trades)
    gross_points = sum(trade.gross_points for trade in trades)
    resolved = wins + losses
    cumulative = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for trade in trades:
        if trade.outcome.value in ("TP", "SL"):
            cumulative += trade.gross_points
            peak = max(peak, cumulative)
            max_drawdown = max(max_drawdown, peak - cumulative)
    decision_counts = {side.value: 0 for side in DecisionSide}
    for record in records:
        decision_counts[record.decision.side.value] += 1
    gross_profit = sum(max(trade.gross_points, 0.0) for trade in trades)
    gross_loss = abs(sum(min(trade.gross_points, 0.0) for trade in trades))
    return {
        "opportunities_evaluated": len(records),
        "prediction_skipped_count": prediction_skipped,
        "decisions": decision_counts,
        "trades": len(trades),
        "wins": wins,
        "losses": losses,
        "win_rate": wins / resolved if resolved else None,
        "gross_points": gross_points,
        "expectancy_per_trade": gross_points / len(trades) if trades else None,
        "profit_factor": gross_profit / gross_loss if gross_loss else None,
        "max_drawdown_points": max_drawdown,
        "entry_blocked_count": sum(record.entry_blocked for record in records),
    }


def replay_trading(
    path: str,
    predictor: ReplayPredictor,
    strategy: Strategy,
    execution: SimulatedExecution,
    *,
    speed: str = "MAX",
    limit: int | None = None,
    lifecycle: OpportunityLifecycle | None = None,
) -> ReplayTradingResult:
    """Replay raw events in order; future events only resolve open positions."""
    replay = replay_session(
        path,
        speed=speed,
        limit=limit,
        schema_version=getattr(predictor, "feature_schema_version", "features-v0"),
    )
    records: list[DecisionRecord] = []
    prediction_skipped = 0
    lifecycle = lifecycle or OpportunityLifecycle()
    for event, snapshot in zip(replay.events, replay.snapshots, strict=True):
        was_open = execution.open_trade is not None
        execution.process_event(event)
        if was_open and execution.open_trade is None:
            lifecycle.on_close(event.timestamp_utc)
        try:
            prediction = predictor.predict(snapshot)
        except (KeyError, TypeError, ValueError):
            prediction_skipped += 1
            continue
        strategy_decision = strategy.decide(prediction)
        decision, state = lifecycle.evaluate(
            event.timestamp_utc,
            snapshot,
            prediction,
            strategy_decision,
            position_open=execution.open_trade is not None,
        )
        blocked = (
            strategy_decision.side is not DecisionSide.NONE
            and decision.side is DecisionSide.NONE
        )
        records.append(DecisionRecord(prediction, decision, blocked, state.to_dict()))
        if decision.side is not DecisionSide.NONE:
            opened = execution.enter(event, decision.side)
            if opened is not None:
                lifecycle.on_open(event.timestamp_utc, decision.side, snapshot)
    execution.finalize()
    record_tuple = tuple(records)
    trade_tuple = execution.trades
    return ReplayTradingResult(
        path=replay.path,
        speed=replay.speed,
        decisions=record_tuple,
        trades=trade_tuple,
        metrics=_metrics(record_tuple, trade_tuple, prediction_skipped),
    )
