"""Small, deterministic candidate comparison and lifecycle telemetry policy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PromotionEvaluation:
    active_score: float
    candidate_score: float
    net_improvement: float
    action: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_score": self.active_score,
            "candidate_score": self.candidate_score,
            "net_improvement": self.net_improvement,
            "action": self.action,
            "reason": self.reason,
        }


def _number(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _branch_score(branch: dict[str, Any]) -> float:
    """Return a bounded composite; higher is better and no metric is a hard gate."""
    replay = branch.get("replay", {}).get("metrics", {})
    evaluation = branch.get("evaluation", {})
    sides = tuple(evaluation.values())
    brier = [
        _number(side.get("test", {}).get("brier_score"), 0.5)
        for side in sides
        if isinstance(side, dict)
    ]
    calibration = [
        _number(side.get("test", {}).get("calibration", {}).get("absolute_rate_gap"), 0.5)
        for side in sides
        if isinstance(side, dict)
    ]
    win_rate = replay.get("win_rate")
    expectancy = _number(replay.get("expectancy_per_trade"))
    profit_factor = replay.get("profit_factor")
    profit_factor_score = math.tanh(math.log(max(_number(profit_factor, 1.0), 1e-9)))
    drawdown = _number(replay.get("max_drawdown_points"))
    opportunities = _number(replay.get("opportunities_evaluated"))
    decisions = replay.get("decisions", {})
    long_count = _number(decisions.get("LONG"))
    short_count = _number(decisions.get("SHORT"))
    total_directional = long_count + short_count
    balance = 1.0 - abs(long_count - short_count) / total_directional if total_directional else 0.0
    return (
        0.25 * math.tanh(expectancy / 25.0)
        + 0.15 * (_number(win_rate, 0.0) * 2.0 - 1.0)
        + 0.15 * profit_factor_score
        - 0.15 * math.tanh(drawdown / 50.0)
        + 0.10 * math.tanh(opportunities / 100.0)
        + 0.10 * (1.0 - sum(brier) / len(brier) if brier else 0.5)
        + 0.05 * (1.0 - sum(calibration) / len(calibration) if calibration else 0.5)
        + 0.05 * balance
    )


def compare_reports(
    active_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    minimum_improvement: float = 0.02,
    severe_regression_tolerance: float = 0.20,
) -> PromotionEvaluation:
    """Compare compact evidence and choose PROMOTE or ARCHIVE."""
    active_score = _branch_score(active_report)
    candidate_score = _branch_score(candidate_report)
    improvement = candidate_score - active_score
    if improvement < -abs(severe_regression_tolerance):
        return PromotionEvaluation(
            active_score, candidate_score, improvement, "ARCHIVE", "severe_regression"
        )
    if improvement >= minimum_improvement:
        return PromotionEvaluation(
            active_score, candidate_score, improvement, "PROMOTE", "better_net_evidence"
        )
    return PromotionEvaluation(
        active_score, candidate_score, improvement, "ARCHIVE", "insufficient_net_improvement"
    )


def real_retraining_due(finalized_real_examples: int, minimum_real_experience: int) -> bool:
    """Only finalized REAL labels can satisfy the configurable learning trigger."""
    return finalized_real_examples >= max(0, minimum_real_experience)
