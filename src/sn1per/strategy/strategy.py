"""Explicit V0 strategy conversion from model probabilities to decisions."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import ExplorationConfig, StrategyConfig
from ..domain import Decision, DecisionSide, Prediction


@dataclass(frozen=True, slots=True)
class Strategy:
    """Convert probabilities into LONG, SHORT, or NONE without hidden gates."""

    long_threshold: float = 0.60
    short_threshold: float = 0.60
    long_edge: float = 0.0
    short_edge: float = 0.0

    def __post_init__(self) -> None:
        if (
            not 0 <= self.long_threshold <= 1
            or not 0 <= self.short_threshold <= 1
            or not 0 <= self.long_edge <= 1
            or not 0 <= self.short_edge <= 1
        ):
            raise ValueError("strategy thresholds must be between zero and one")

    @classmethod
    def from_config(cls, config: StrategyConfig) -> "Strategy":
        return cls(config.long_threshold, config.short_threshold)

    @classmethod
    def for_model(
        cls,
        config: StrategyConfig,
        exploration: ExplorationConfig,
        *,
        model_maturity: str | None,
    ) -> "Strategy":
        """Apply optional exploratory calibration only to EXPLORATORY models."""
        if (
            exploration.enabled
            and model_maturity == "EXPLORATORY"
            and exploration.long_threshold is not None
            and exploration.short_threshold is not None
            and exploration.long_edge is not None
            and exploration.short_edge is not None
        ):
            return cls(
                exploration.long_threshold,
                exploration.short_threshold,
                exploration.long_edge,
                exploration.short_edge,
            )
        return cls.from_config(config)

    def decide(self, prediction: Prediction) -> Decision:
        long_eligible = (
            prediction.p_long >= self.long_threshold
            and prediction.p_long - prediction.p_short >= self.long_edge
        )
        short_eligible = (
            prediction.p_short >= self.short_threshold
            and prediction.p_short - prediction.p_long >= self.short_edge
        )
        # Intelligence V2 supplies an independently computed setup-quality
        # actionability signal.  Strategy remains the action authority: it
        # applies its thresholds after honoring an explicit V2 suppression or
        # direction constraint.  V0/V1 predictions leave model_signal unset.
        if prediction.model_signal is DecisionSide.NONE:
            return Decision(
                prediction.timestamp_utc,
                DecisionSide.NONE,
                max(prediction.p_long, prediction.p_short),
                ("v2_setup_not_actionable",),
            )
        if prediction.model_signal in (DecisionSide.LONG, DecisionSide.SHORT):
            long_eligible = long_eligible and prediction.model_signal is DecisionSide.LONG
            short_eligible = short_eligible and prediction.model_signal is DecisionSide.SHORT
        if long_eligible and prediction.p_long > prediction.p_short:
            return Decision(
                prediction.timestamp_utc,
                DecisionSide.LONG,
                prediction.p_long,
                ("long_threshold",),
            )
        if short_eligible and prediction.p_short > prediction.p_long:
            return Decision(
                prediction.timestamp_utc,
                DecisionSide.SHORT,
                prediction.p_short,
                ("short_threshold",),
            )
        reason = "probability_tie" if prediction.p_long == prediction.p_short else "below_threshold"
        return Decision(
            prediction.timestamp_utc,
            DecisionSide.NONE,
            max(prediction.p_long, prediction.p_short),
            (reason,),
        )
