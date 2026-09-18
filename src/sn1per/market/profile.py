"""Streaming real-market statistics and causal label profiles."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from ..domain import MarketEvent
from ..features import FEATURE_NAMES, FeatureEngine
from ..labels.contracts import LabelOutcome, LabelSide
from .coverage import COVERAGE_SCHEMA_VERSION
from .source import RAW_TICK_COLUMNS

PROFILE_SCHEMA_VERSION = "market-profile-v1"


@dataclass(slots=True)
class _Stats:
    count: int = 0
    minimum: float = math.inf
    maximum: float = -math.inf
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        if not math.isfinite(value):
            return
        self.count += 1
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def result(self) -> dict[str, float | int | None]:
        return {
            "count": self.count,
            "min": self.minimum if self.count else None,
            "max": self.maximum if self.count else None,
            "mean": self.mean if self.count else None,
            "std": math.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else None,
        }


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    result = _Stats()
    for value in values:
        result.add(float(value))
    return result.result()


def _price_arrays(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bid = frame.get_column("bid").cast(pl.Float64).to_numpy()
    ask = frame.get_column("ask").cast(pl.Float64).to_numpy()
    last = frame.get_column("last").cast(pl.Float64).to_numpy()
    valid_last = np.isfinite(last) & (last > 0)
    midpoint = (bid + ask) / 2
    valid_midpoint = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > 0)
    price = np.where(valid_last, last, np.where(valid_midpoint, midpoint, bid))
    high = np.where(valid_midpoint, np.maximum(bid, ask), price)
    low = np.where(valid_midpoint, np.minimum(bid, ask), price)
    return price, high, low


def _next_crossings(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Find the first future value meeting each threshold in O(n log n)."""
    result = np.full(values.shape[0], -1, dtype=np.int64)
    record_values: list[float] = []
    record_indices: list[int] = []
    negative_values: list[float] = []
    for index in range(values.shape[0] - 1, -1, -1):
        threshold = thresholds[index]
        if math.isfinite(float(threshold)) and negative_values:
            position = bisect_right(negative_values, -float(threshold)) - 1
            if position >= 0:
                result[index] = record_indices[position]
        value = float(values[index])
        if not math.isfinite(value):
            continue
        while record_values and record_values[-1] <= value:
            record_values.pop()
            record_indices.pop()
            negative_values.pop()
        record_values.append(value)
        record_indices.append(index)
        negative_values.append(-value)
    return result


def _empty_labels() -> dict[str, dict[str, int]]:
    return {
        side.value: {outcome.value: 0 for outcome in LabelOutcome}
        for side in (LabelSide.LONG, LabelSide.SHORT)
    }


def _label_profile(
    frame: pl.DataFrame, ready: np.ndarray, target_points: float, stop_points: float
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, dict[str, float | int | None]],
    dict[str, dict[str, dict[str, int]]],
    dict[str, int],
]:
    ready = ready[ready < frame.height - 1]
    price, high, low = _price_arrays(frame)
    bid = frame.get_column("bid").cast(pl.Float64).to_numpy()
    ask = frame.get_column("ask").cast(pl.Float64).to_numpy()
    timestamps = frame.get_column("timestamp_utc").to_list()
    labels = _empty_labels()
    time_stats = {side.value: _Stats() for side in (LabelSide.LONG, LabelSide.SHORT)}
    by_hour = {
        side.value: {
            str(hour): {outcome.value: 0 for outcome in LabelOutcome}
            for hour in range(24)
        }
        for side in (LabelSide.LONG, LabelSide.SHORT)
    }
    supervised = {side.value: 0 for side in (LabelSide.LONG, LabelSide.SHORT)}
    candidate = np.zeros(frame.height, dtype=bool)
    candidate[ready] = True
    long_entry = np.where(np.isfinite(ask) & (ask > 0), ask, price)
    short_entry = np.where(np.isfinite(bid) & (bid > 0), bid, price)
    long_target = np.where(candidate, long_entry + target_points, np.nan)
    long_stop = np.where(candidate, -(long_entry - stop_points), np.nan)
    short_target = np.where(candidate, -(short_entry - target_points), np.nan)
    short_stop = np.where(candidate, short_entry + stop_points, np.nan)
    long_target_index = _next_crossings(high, long_target)
    long_stop_index = _next_crossings(-low, long_stop)
    short_target_index = _next_crossings(-low, short_target)
    short_stop_index = _next_crossings(high, short_stop)
    for side, target_indices, stop_indices in (
        (LabelSide.LONG, long_target_index, long_stop_index),
        (LabelSide.SHORT, short_target_index, short_stop_index),
    ):
        previous_timestamp: datetime | None = None
        for index in ready:
            target_index = int(target_indices[index])
            stop_index = int(stop_indices[index])
            if target_index < 0 and stop_index < 0:
                outcome = LabelOutcome.UNRESOLVED
                outcome_index = -1
            elif stop_index < 0 or (
                target_index >= 0 and timestamps[target_index] < timestamps[stop_index]
            ):
                outcome = LabelOutcome.TP
                outcome_index = target_index
            elif target_index < 0 or timestamps[stop_index] < timestamps[target_index]:
                outcome = LabelOutcome.SL
                outcome_index = stop_index
            else:
                outcome = LabelOutcome.AMBIGUOUS
                outcome_index = target_index if target_index >= 0 else stop_index
            timestamp = timestamps[index].astimezone(timezone.utc)
            if previous_timestamp == timestamp:
                continue
            previous_timestamp = timestamp
            labels[side.value][outcome.value] += 1
            by_hour[side.value][str(timestamp.hour)][outcome.value] += 1
            if outcome in (LabelOutcome.TP, LabelOutcome.SL):
                supervised[side.value] += 1
                if outcome_index >= 0:
                    time_stats[side.value].add(
                        max(0.0, (timestamps[outcome_index] - timestamp).total_seconds())
                    )
    return (
        labels,
        {side: stats.result() for side, stats in time_stats.items()},
        by_hour,
        supervised,
    )


def profile_session(
    path: str | Path, *, target_points: float = 50, stop_points: float = 25
) -> dict[str, object]:
    """Profile one raw session while retaining only bounded feature state/statistics."""
    frame = pl.read_parquet(path, columns=list(RAW_TICK_COLUMNS))
    if frame.height == 0:
        raise ValueError(f"session contains no ticks: {path}")
    missing = [column for column in RAW_TICK_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"session is missing columns: {', '.join(missing)}")
    timestamps = frame.get_column("timestamp_utc").to_list()
    symbols = sorted({str(value) for value in frame.get_column("symbol").to_list()})
    seconds = np.asarray([timestamp.timestamp() for timestamp in timestamps], dtype=np.float64)
    price, _, _ = _price_arrays(frame)
    returns = (
        np.divide(
            price[1:],
            price[:-1],
            out=np.full(max(0, len(price) - 1), np.nan),
            where=price[:-1] > 0,
        )
        - 1
    )
    log_returns = np.log1p(returns[np.isfinite(returns)])
    price_deltas = np.diff(price)
    observed_steps = np.abs(price_deltas)
    observed_steps = observed_steps[np.isfinite(observed_steps) & (observed_steps > 0)]
    inferred_tick = float(np.min(observed_steps)) if len(observed_steps) else 1.0
    robust_log_returns = np.log1p(
        np.clip(price_deltas, -10 * inferred_tick, 10 * inferred_tick) / price[:-1]
    )
    short_returns = price[5:] / price[:-5] - 1 if len(price) > 5 else np.array([])
    intervals = np.diff(seconds)
    bid = frame.get_column("bid").cast(pl.Float64).to_numpy()
    ask = frame.get_column("ask").cast(pl.Float64).to_numpy()
    spread_values = ask - bid
    valid_spread = (
        np.isfinite(bid)
        & np.isfinite(ask)
        & (bid > 0)
        & (ask >= bid)
    )
    spread = spread_values[valid_spread]
    volume = frame.get_column("volume").cast(pl.Float64).to_numpy()
    engine = FeatureEngine()
    feature_stats = {name: _Stats() for name in FEATURE_NAMES}
    ready_indices: list[int] = []
    for index, row in enumerate(frame.iter_rows(named=False)):
        timestamp, symbol, bid, ask, last, row_volume, _flags, sequence = row
        snapshot = engine.update(
            MarketEvent(
                timestamp_utc=timestamp,
                bid=float(bid),
                ask=float(ask),
                last=float(last),
                volume=float(row_volume),
                source_sequence=sequence,
                symbol_context=str(symbol),
            )
        )
        if set(FEATURE_NAMES).issubset(snapshot.numeric_features):
            ready_indices.append(index)
            for name, value in snapshot.numeric_features.items():
                if name in feature_stats:
                    feature_stats[name].add(float(value))
    labels, time_to_outcome, by_hour, supervised = _label_profile(
        frame, np.asarray(ready_indices, dtype=np.int64), target_points, stop_points
    )
    reversal = (
        float(np.mean(np.sign(returns[1:]) == -np.sign(returns[:-1])))
        if len(returns) > 1
        else None
    )
    absolute_returns = np.abs(log_returns)
    robust_absolute_returns = np.abs(robust_log_returns)
    return_autocorrelation = (
        float(np.corrcoef(log_returns[:-1], log_returns[1:])[0, 1])
        if len(log_returns) > 2 and np.std(log_returns) > 0
        else None
    )
    volatility_clustering = (
        float(np.corrcoef(absolute_returns[:-1], absolute_returns[1:])[0, 1])
        if len(absolute_returns) > 2 and np.std(absolute_returns) > 0
        else None
    )
    robust_return_autocorrelation = (
        float(np.corrcoef(robust_log_returns[:-1], robust_log_returns[1:])[0, 1])
        if len(robust_log_returns) > 2 and np.std(robust_log_returns) > 0
        else None
    )
    robust_volatility_clustering = (
        float(
            np.corrcoef(robust_absolute_returns[:-1], robust_absolute_returns[1:])[0, 1]
        )
        if len(robust_absolute_returns) > 2 and np.std(robust_absolute_returns) > 0
        else None
    )
    return {
        "session_id": Path(path).stem,
        "file": Path(path).name,
        "symbols": symbols,
        "tick_count": frame.height,
        "first_timestamp_utc": timestamps[0].astimezone(timezone.utc).isoformat(),
        "last_timestamp_utc": timestamps[-1].astimezone(timezone.utc).isoformat(),
        "duration_seconds": float(seconds[-1] - seconds[0]),
        "raw": {
            "tick_intervals_seconds": _stats(intervals),
            "tick_rate_per_second": (
                _stats(1 / intervals[intervals > 0])
                if np.any(intervals > 0)
                else _stats(np.array([]))
            ),
            "spread": _stats(spread),
            "volume": _stats(volume),
            "duplicate_timestamp_count": int(len(timestamps) - len(set(timestamps))),
        },
        "price_dynamics": {
            "tick_returns": _stats(returns),
            "return_5_ticks": _stats(short_returns),
            "realized_volatility_log_return": _stats(log_returns),
            "range": _stats(np.array([np.nanmax(price) - np.nanmin(price)])),
            "reversal_ratio": reversal,
            "return_autocorrelation_lag1": return_autocorrelation,
            "volatility_clustering_abs_return_lag1": volatility_clustering,
            "robust_return_autocorrelation_lag1": robust_return_autocorrelation,
            "robust_volatility_clustering_abs_return_lag1": robust_volatility_clustering,
        },
        "feature_ready_snapshot_count": len(ready_indices),
        "feature_distributions": {name: stats.result() for name, stats in feature_stats.items()},
        "label_counts": labels,
        "time_to_outcome_seconds": time_to_outcome,
        "label_counts_by_utc_hour": by_hour,
        "supervised_examples": supervised | {"total": sum(supervised.values())},
    }


def _overlap_groups(sessions: list[dict[str, object]]) -> list[dict[str, object]]:
    parent = list(range(len(sessions)))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left, first in enumerate(sessions):
        for right in range(left + 1, len(sessions)):
            second = sessions[right]
            first_start = datetime.fromisoformat(str(first["first_timestamp_utc"]))
            first_end = datetime.fromisoformat(str(first["last_timestamp_utc"]))
            second_start = datetime.fromisoformat(str(second["first_timestamp_utc"]))
            second_end = datetime.fromisoformat(str(second["last_timestamp_utc"]))
            start = max(first_start, second_start)
            end = min(first_end, second_end)
            if start < end:
                first_duration = max(1.0, first["duration_seconds"])
                second_duration = max(1.0, second["duration_seconds"])
                overlap = (end - start).total_seconds()
                if overlap / min(first_duration, second_duration) >= 0.95:
                    union(left, right)
    groups: dict[int, list[dict[str, object]]] = {}
    for index, session in enumerate(sessions):
        groups.setdefault(find(index), []).append(session)
    result = []
    for members in groups.values():
        canonical = max(members, key=lambda item: (item["tick_count"], str(item["session_id"])))
        result.append(
            {
                "canonical_session_id": canonical["session_id"],
                "member_session_ids": sorted(str(item["session_id"]) for item in members),
                "member_count": len(members),
                "canonical_reason": "largest observed tick count in overlapping interval",
            }
        )
    return sorted(result, key=lambda item: str(item["canonical_session_id"]))


def profile_recorded_sessions(
    data_dir: str | Path = "data", *, target_points: float = 50, stop_points: float = 25
) -> dict[str, object]:
    root = Path(data_dir)
    paths = tuple(sorted(root.glob("raw/ticks/**/*.parquet"), key=lambda item: item.as_posix()))
    sessions = [
        profile_session(path, target_points=target_points, stop_points=stop_points)
        for path in paths
    ]
    groups = _overlap_groups(sessions)
    canonical_ids = {str(group["canonical_session_id"]) for group in groups}
    independent = [session for session in sessions if str(session["session_id"]) in canonical_ids]
    supervised = {
        side: sum(int(session["supervised_examples"][side]) for session in independent)
        for side in ("LONG", "SHORT")
    }
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "coverage_schema_version": COVERAGE_SCHEMA_VERSION,
        "data_root": root.name or ".",
        "stored_session_count": len(sessions),
        "independent_session_count": len(independent),
        "overlap_groups": groups,
        "independent_session_ids": sorted(canonical_ids),
        "supervised_examples": supervised | {"total": sum(supervised.values())},
        "temporal_train_validation_test_possible": all(
            int(supervised[side]) >= 3 for side in ("LONG", "SHORT")
        ) and len(independent) >= 1,
        "sessions": sessions,
    }
