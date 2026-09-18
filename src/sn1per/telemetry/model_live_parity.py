"""Deterministic parity checks for authoritative live decision cycles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..domain import LiveDecisionCycle
from .model_live import ModelLiveTelemetry

_FIELDS = (
    "prediction_id",
    "p_long",
    "p_short",
    "directional_edge",
    "model_signal",
    "final_action",
    "block_reason",
    "execution_linkage",
    "cycle_sequence",
    "strategy_eligible",
    "execution_attempted",
    "execution_status",
)


@dataclass(frozen=True, slots=True)
class ModelLiveParityReport:
    checked_cycles: int
    mismatch_counts: dict[str, int]
    missing_cycles: int = 0

    @property
    def unexplained_mismatches(self) -> int:
        return self.missing_cycles + sum(self.mismatch_counts.values())

    @property
    def passed(self) -> bool:
        return self.unexplained_mismatches == 0


def diagnose_model_live_parity(
    cycles: Iterable[LiveDecisionCycle], telemetry: ModelLiveTelemetry
) -> ModelLiveParityReport:
    """Compare supplied authoritative cycles with bounded Model Live entries."""
    expected = tuple(cycles)
    observed = {entry.cycle.cycle_id: entry for entry in telemetry.recent_history
                if entry.cycle is not None}
    mismatch_counts = {field: 0 for field in _FIELDS}
    missing = 0
    for cycle in expected:
        entry = observed.get(cycle.cycle_id)
        if entry is None:
            missing += 1
            continue
        observed_cycle = entry.cycle
        if entry.prediction_id != cycle.prediction_id:
            mismatch_counts["prediction_id"] += 1
        if entry.p_long != cycle.p_long:
            mismatch_counts["p_long"] += 1
        if entry.p_short != cycle.p_short:
            mismatch_counts["p_short"] += 1
        if entry.directional_edge != cycle.directional_edge:
            mismatch_counts["directional_edge"] += 1
        if observed_cycle is None or observed_cycle.model_signal is not cycle.model_signal:
            mismatch_counts["model_signal"] += 1
        if observed_cycle is None or observed_cycle.final_action != cycle.final_action:
            mismatch_counts["final_action"] += 1
        if observed_cycle is None or observed_cycle.block_reason != cycle.block_reason:
            mismatch_counts["block_reason"] += 1
        for field in (
            "cycle_sequence",
            "strategy_eligible",
            "execution_attempted",
            "execution_status",
        ):
            if observed_cycle is None or getattr(observed_cycle, field) != getattr(cycle, field):
                mismatch_counts[field] += 1
        if observed_cycle is None or (
            observed_cycle.cycle_id,
            observed_cycle.order_id,
            observed_cycle.deal_id,
        ) != (cycle.cycle_id, cycle.order_id, cycle.deal_id):
            mismatch_counts["execution_linkage"] += 1
    return ModelLiveParityReport(len(expected), mismatch_counts, missing)
