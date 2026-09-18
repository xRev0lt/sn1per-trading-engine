"""Offline-only causal LONG/SHORT barrier labeling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from ..domain import MarketEvent
from .contracts import LABEL_SCHEMA_VERSION, LabelOutcome, LabelSide, OpportunityLabel


class LabelingError(ValueError):
    """Raised when the chronological labeling input is invalid."""


def _valid(value: float | int | None) -> bool:
    return value is not None and math.isfinite(float(value)) and float(value) > 0


def _reference_price(event: MarketEvent) -> float | None:
    if _valid(event.last):
        return float(event.last)
    if _valid(event.bid) and _valid(event.ask):
        return (float(event.bid) + float(event.ask)) / 2
    for value in (event.bid, event.ask):
        if _valid(value):
            return float(value)
    return None


def _entry_price(event: MarketEvent, side: LabelSide) -> float | None:
    executable = event.ask if side is LabelSide.LONG else event.bid
    return float(executable) if _valid(executable) else _reference_price(event)


def _barrier_price(event: MarketEvent, side: LabelSide) -> float | None:
    executable = event.bid if side is LabelSide.LONG else event.ask
    return float(executable) if _valid(executable) else _reference_price(event)


@dataclass(frozen=True, slots=True)
class LabelingResult:
    labels: tuple[OpportunityLabel, ...]
    candidate_timestamp_count: int
    eligible_timestamp_count: int
    skipped_timestamp_count: int

    @property
    def outcome_counts(self) -> dict[str, int]:
        return {
            outcome.value: sum(label.outcome is outcome for label in self.labels)
            for outcome in LabelOutcome
        }


class OfflineLabeler:
    """Label future barrier outcomes; this is never used by online/live code."""

    def __init__(
        self, target_points: float = 50, stop_points: float = 25, session_id: str | None = None
    ) -> None:
        if target_points <= 0 or stop_points <= 0:
            raise LabelingError("target and stop points must be positive")
        self.target_points = float(target_points)
        self.stop_points = float(stop_points)
        self.session_id = session_id

    def label(
        self,
        events: Iterable[MarketEvent],
        candidate_indices: Iterable[int] | None = None,
    ) -> LabelingResult:
        stream = list(events)
        self._validate_stream(stream)
        candidates = (
            list(range(max(0, len(stream) - 1)))
            if candidate_indices is None
            else sorted(set(candidate_indices))
        )
        if any(index < 0 or index >= len(stream) for index in candidates):
            raise LabelingError("candidate index is outside the event stream")
        labels: list[OpportunityLabel] = []
        eligible_count = 0
        for index in candidates:
            if index >= len(stream) - 1:
                continue
            candidate = stream[index]
            side_labels = []
            for side in (LabelSide.LONG, LabelSide.SHORT):
                label = self._label_candidate(stream, index, candidate, side)
                if label is not None:
                    side_labels.append(label)
            if side_labels:
                eligible_count += 1
                labels.extend(side_labels)
        return LabelingResult(
            labels=tuple(labels),
            candidate_timestamp_count=len(candidates),
            eligible_timestamp_count=eligible_count,
            skipped_timestamp_count=len(candidates) - eligible_count,
        )

    @staticmethod
    def _validate_stream(events: list[MarketEvent]) -> None:
        previous_timestamp: datetime | None = None
        previous_sequence: int | None = None
        for event in events:
            timestamp = event.timestamp_utc
            if timestamp.tzinfo is None:
                raise LabelingError("market event timestamps must be timezone-aware")
            timestamp = timestamp.astimezone(timezone.utc)
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise LabelingError("market events must be chronological")
            if (
                event.source_sequence is not None
                and previous_sequence is not None
                and event.source_sequence <= previous_sequence
            ):
                raise LabelingError("source sequences must be strictly increasing")
            previous_timestamp = timestamp
            if event.source_sequence is not None:
                previous_sequence = event.source_sequence

    def _label_candidate(
        self,
        events: list[MarketEvent],
        candidate_index: int,
        candidate: MarketEvent,
        side: LabelSide,
    ) -> OpportunityLabel | None:
        entry = _entry_price(candidate, side)
        if entry is None:
            return None
        if side is LabelSide.LONG:
            target = entry + self.target_points
            stop = entry - self.stop_points
        else:
            target = entry - self.target_points
            stop = entry + self.stop_points

        outcome = LabelOutcome.UNRESOLVED
        outcome_timestamp: datetime | None = None
        outcome_seconds: float | None = None
        first_hit_outcome: LabelOutcome | None = None
        first_hit_timestamp: datetime | None = None
        for future in events[candidate_index + 1 :]:
            timestamp = future.timestamp_utc.astimezone(timezone.utc)
            if first_hit_timestamp is not None and timestamp != first_hit_timestamp:
                break
            barrier = _barrier_price(future, side)
            if barrier is None:
                continue
            target_hit, stop_hit = self._barriers_hit(future, side, target, stop, barrier)
            if not target_hit and not stop_hit:
                continue
            if target_hit and stop_hit:
                outcome = LabelOutcome.AMBIGUOUS
                outcome_timestamp = timestamp
                outcome_seconds = None
                break
            hit_outcome = LabelOutcome.TP if target_hit else LabelOutcome.SL
            if first_hit_timestamp is not None and hit_outcome is not first_hit_outcome:
                outcome = LabelOutcome.AMBIGUOUS
                outcome_timestamp = timestamp
                outcome_seconds = None
                break
            first_hit_outcome = hit_outcome
            first_hit_timestamp = timestamp
        if (
            outcome is not LabelOutcome.AMBIGUOUS
            and first_hit_timestamp is not None
            and first_hit_outcome is not None
        ):
            outcome = first_hit_outcome
            outcome_timestamp = first_hit_timestamp
            outcome_seconds = (
                first_hit_timestamp - candidate.timestamp_utc.astimezone(timezone.utc)
            ).total_seconds()
        return OpportunityLabel(
            label_schema_version=LABEL_SCHEMA_VERSION,
            timestamp_utc=candidate.timestamp_utc.astimezone(timezone.utc),
            side=side,
            entry_price=entry,
            target_price=target,
            stop_price=stop,
            outcome=outcome,
            outcome_timestamp_utc=outcome_timestamp,
            time_to_outcome_seconds=outcome_seconds,
            source_sequence=candidate.source_sequence,
            symbol_context=candidate.symbol_context,
            session_id=self.session_id,
        )

    @staticmethod
    def _barriers_hit(
        event: MarketEvent,
        side: LabelSide,
        target: float,
        stop: float,
        barrier: float,
    ) -> tuple[bool, bool]:
        target_hit = barrier >= target if side is LabelSide.LONG else barrier <= target
        stop_hit = barrier <= stop if side is LabelSide.LONG else barrier >= stop
        if _valid(event.bid) and _valid(event.ask):
            low = min(float(event.bid), float(event.ask))
            high = max(float(event.bid), float(event.ask))
            if side is LabelSide.LONG:
                target_hit = target_hit or high >= target
                stop_hit = stop_hit or low <= stop
            else:
                target_hit = target_hit or low <= target
                stop_hit = stop_hit or high >= stop
        return target_hit, stop_hit
