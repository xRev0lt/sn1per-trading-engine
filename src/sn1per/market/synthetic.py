"""Deterministic, regime-aware synthetic WIN ticks calibrated from real sessions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import numpy as np
import polars as pl

from ..domain import MarketEvent
from .profile import profile_session
from .recorder import RecordingMetadata, TickRecorder

SYNTHETIC_CALIBRATION_SCHEMA_VERSION = "synthetic-calibration-v1"
SYNTHETIC_SESSION_SCHEMA_VERSION = "synthetic-session-v1"
SYNTHETIC_REGIMES = ("TREND_UP", "TREND_DOWN", "RANGE", "LOW_VOL", "HIGH_VOL")
_CALIBRATION_SAMPLE_LIMIT = 8192
_TEMPORAL_BLOCK_LENGTH = 2048
_TEMPORAL_BLOCK_LIMIT = 512

TemporalBlock = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


@dataclass(frozen=True, slots=True)
class SyntheticCalibration:
    schema_version: str
    source_session_id: str
    symbol: str
    first_timestamp_utc: datetime
    initial_price: float
    tick_size: float
    mean_log_return: float
    mean_price_delta: float
    mean_interval_seconds: float
    regime_frequencies: dict[str, float]
    regime_durations: dict[str, dict[str, float | int | None]]
    transitions: dict[str, dict[str, float]]
    returns_by_regime: dict[str, tuple[float, ...]]
    intervals_by_regime: dict[str, tuple[float, ...]]
    spreads_by_regime: dict[str, tuple[float, ...]]
    volumes_by_regime: dict[str, tuple[float, ...]]
    temporal_blocks_by_regime: dict[str, tuple[TemporalBlock, ...]]

    def report(self) -> dict[str, object]:
        def stats(values: tuple[float, ...]) -> dict[str, float | int | None]:
            if not values:
                return {"count": 0, "min": None, "max": None, "mean": None, "std": None}
            array = np.asarray(values, dtype=np.float64)
            return {
                "count": len(values),
                "min": float(np.min(array)),
                "max": float(np.max(array)),
                "mean": float(np.mean(array)),
                "std": float(np.std(array, ddof=1)) if len(values) > 1 else 0.0,
            }

        return {
            "schema_version": self.schema_version,
            "source_session_id": self.source_session_id,
            "symbol": self.symbol,
            "first_timestamp_utc": self.first_timestamp_utc.isoformat(),
            "initial_price": self.initial_price,
            "tick_size": self.tick_size,
            "mean_log_return": self.mean_log_return,
            "mean_price_delta": self.mean_price_delta,
            "mean_interval_seconds": self.mean_interval_seconds,
            "regime_definitions": {
                "TREND_UP": "causal rolling return positive outside volatility tails",
                "TREND_DOWN": "causal rolling return negative outside volatility tails",
                "RANGE": "causal rolling return near zero outside volatility tails",
                "LOW_VOL": "causal rolling volatility at or below the 25th percentile",
                "HIGH_VOL": "causal rolling volatility at or above the 75th percentile",
            },
            "regime_frequencies": self.regime_frequencies,
            "regime_durations": self.regime_durations,
            "transitions": self.transitions,
            "return_distributions": {
                regime: stats(values) for regime, values in self.returns_by_regime.items()
            },
            "tick_interval_distributions": {
                regime: stats(values) for regime, values in self.intervals_by_regime.items()
            },
            "spread_distributions": {
                regime: stats(values) for regime, values in self.spreads_by_regime.items()
            },
            "volume_distributions": {
                regime: stats(values) for regime, values in self.volumes_by_regime.items()
            },
        }


def _sample(values: np.ndarray, limit: int = _CALIBRATION_SAMPLE_LIMIT) -> tuple[float, ...]:
    values = values[np.isfinite(values)]
    if not len(values):
        return ()
    if len(values) <= limit:
        return tuple(float(value) for value in values)
    indexes = np.linspace(0, len(values) - 1, limit, dtype=np.int64)
    return tuple(float(value) for value in values[indexes])


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "min": None, "max": None, "mean": None, "std": None}
    return {
        "count": int(len(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _regimes(log_returns: np.ndarray, window: int = 20) -> np.ndarray:
    count = len(log_returns)
    if not count:
        return np.empty(0, dtype=object)
    cumulative = np.concatenate(([0.0], np.cumsum(log_returns)))
    rolling_sum = cumulative[1:] - np.concatenate((np.zeros(window), cumulative[:-window]))[:count]
    rolling_count = np.minimum(np.arange(1, count + 1), window)
    rolling_mean = rolling_sum / rolling_count
    squared = log_returns * log_returns
    cumulative_sq = np.concatenate(([0.0], np.cumsum(squared)))
    rolling_sq = (
        cumulative_sq[1:] - np.concatenate((np.zeros(window), cumulative_sq[:-window]))[:count]
    )
    rolling_var = np.maximum(0.0, rolling_sq / rolling_count - rolling_mean * rolling_mean)
    volatility = np.sqrt(rolling_var)
    low_threshold, high_threshold = np.quantile(volatility, (0.25, 0.75))
    result = np.full(count, "RANGE", dtype=object)
    result[volatility <= low_threshold] = "LOW_VOL"
    result[volatility >= high_threshold] = "HIGH_VOL"
    neutral = (volatility > low_threshold) & (volatility < high_threshold)
    result[neutral & (rolling_mean > 0)] = "TREND_UP"
    result[neutral & (rolling_mean < 0)] = "TREND_DOWN"
    return result


def calibrate_session(path: str | Path, *, tick_size: float | None = None) -> SyntheticCalibration:
    """Calibrate only from an immutable real session; no synthetic labels are created."""
    frame = pl.read_parquet(
        path, columns=["timestamp_utc", "symbol", "bid", "ask", "last", "volume"]
    )
    if frame.height < 3:
        raise ValueError("at least three real ticks are required for synthetic calibration")
    timestamps = frame["timestamp_utc"].to_list()
    symbols = sorted({str(value) for value in frame["symbol"].to_list()})
    if len(symbols) != 1:
        raise ValueError("calibration session must contain one source contract")
    bid = frame["bid"].cast(pl.Float64).to_numpy()
    ask = frame["ask"].cast(pl.Float64).to_numpy()
    last = frame["last"].cast(pl.Float64).to_numpy()
    valid_quote = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)
    midpoint = (bid + ask) / 2
    valid_last = np.isfinite(last) & (last > 0)
    # Match the production profile's price precedence: last trade first,
    # quote midpoint only when a last trade is unavailable.
    price = np.where(valid_last, last, midpoint)
    valid = np.isfinite(price) & (price > 0)
    if int(np.sum(valid)) < 3:
        raise ValueError("calibration session contains fewer than three valid prices")
    if not np.all(valid):
        timestamps = [timestamp for timestamp, keep in zip(timestamps, valid) if keep]
        bid = bid[valid]
        ask = ask[valid]
        price = price[valid]
        valid_quote = valid_quote[valid]
    price_deltas = np.diff(price)
    differences = np.abs(price_deltas)
    observed_steps = differences[np.isfinite(differences) & (differences > 0)]
    inferred_tick = float(np.min(observed_steps)) if len(observed_steps) else 1.0
    inferred_tick = max(round(inferred_tick, 8), 1e-8)
    selected_tick = inferred_tick if tick_size is None else float(tick_size)
    if selected_tick <= 0 or not math.isfinite(selected_tick):
        raise ValueError("tick size must be positive and finite")
    # Ignore malformed quote/trade jumps when deriving regimes and blocks. Raw
    # history remains untouched; only the synthetic calibration path is robustified.
    model_deltas = np.clip(price_deltas, -10 * selected_tick, 10 * selected_tick)
    log_returns = np.log1p(model_deltas / price[:-1])
    regime_per_return = _regimes(log_returns)
    intervals = np.diff(np.asarray([stamp.timestamp() for stamp in timestamps], dtype=np.float64))
    # Preserve the real duplicate-timestamp mass while keeping generated events
    # strictly increasing for the recorder/feature pipeline. The source clock is
    # millisecond-oriented, so 1ms is the smallest useful monotonic surrogate.
    positive_intervals = np.where(intervals >= 0, np.maximum(intervals, 0.001), np.nan)
    spread = np.where(valid_quote, ask - bid, np.nan)
    volumes = frame["volume"].cast(pl.Float64).to_numpy()
    if len(volumes) != len(price):
        volumes = volumes[valid]
    regimes = {}
    durations: dict[str, list[int]] = {regime: [] for regime in SYNTHETIC_REGIMES}
    transitions = {
        regime: {target: 0 for target in SYNTHETIC_REGIMES} for regime in SYNTHETIC_REGIMES
    }
    for regime in SYNTHETIC_REGIMES:
        indexes = np.flatnonzero(regime_per_return == regime)
        regimes[regime] = indexes
        if len(indexes):
            runs = np.split(indexes, np.where(np.diff(indexes) != 1)[0] + 1)
            durations[regime].extend(len(run) for run in runs)
            for index in indexes[:-1]:
                transitions[regime][str(regime_per_return[index + 1])] += 1
    total = max(1, len(regime_per_return))
    frequency = {regime: len(regimes[regime]) / total for regime in SYNTHETIC_REGIMES}
    transition_probabilities = {}
    for regime in SYNTHETIC_REGIMES:
        row_total = sum(transitions[regime].values())
        transition_probabilities[regime] = {
            target: transitions[regime][target] / row_total if row_total else frequency[target]
            for target in SYNTHETIC_REGIMES
        }

    def duration_stats(regime: str) -> dict[str, float | int | None]:
        return _stats(np.asarray(durations[regime], dtype=np.float64))

    def regime_samples(values: np.ndarray, regime: str, offset: int = 0) -> tuple[float, ...]:
        indexes = regimes[regime]
        return _sample(values[indexes + offset]) if len(indexes) else ()

    temporal_blocks: dict[str, tuple[TemporalBlock, ...]] = {}

    def aligned_block(values: np.ndarray, indexes: np.ndarray) -> np.ndarray:
        return np.asarray(values[indexes], dtype=np.float64)

    for regime in SYNTHETIC_REGIMES:
        blocks: list[TemporalBlock] = []
        starts = np.flatnonzero(regime_per_return == regime)
        for start in starts[:: max(1, _TEMPORAL_BLOCK_LENGTH // 2)]:
            remaining = len(log_returns) - int(start)
            if remaining < 64:
                continue
            block_length = min(_TEMPORAL_BLOCK_LENGTH, remaining)
            selected = np.arange(start, start + block_length, dtype=np.int64)
            block = (
                aligned_block(log_returns, selected),
                aligned_block(positive_intervals, selected),
                aligned_block(spread, selected),
                aligned_block(volumes[:-1], selected),
                aligned_block(model_deltas, selected),
            )
            if len(block[0]):
                blocks.append(block)
        temporal_blocks[regime] = tuple(blocks[:_TEMPORAL_BLOCK_LIMIT])

    return SyntheticCalibration(
        schema_version=SYNTHETIC_CALIBRATION_SCHEMA_VERSION,
        source_session_id=Path(path).stem,
        symbol=symbols[0],
        first_timestamp_utc=timestamps[0].astimezone(timezone.utc),
        initial_price=float(price[-1]),
        tick_size=selected_tick,
        mean_log_return=float(np.mean(log_returns)),
        mean_price_delta=float(np.mean(model_deltas)),
        mean_interval_seconds=float(np.mean(positive_intervals[np.isfinite(positive_intervals)])),
        regime_frequencies=frequency,
        regime_durations={regime: duration_stats(regime) for regime in SYNTHETIC_REGIMES},
        transitions=transition_probabilities,
        returns_by_regime={
            regime: regime_samples(log_returns, regime) for regime in SYNTHETIC_REGIMES
        },
        intervals_by_regime={
            regime: regime_samples(positive_intervals, regime) for regime in SYNTHETIC_REGIMES
        },
        spreads_by_regime={
            regime: regime_samples(spread[:-1], regime) for regime in SYNTHETIC_REGIMES
        },
        volumes_by_regime={
            regime: regime_samples(volumes[:-1], regime) for regime in SYNTHETIC_REGIMES
        },
        temporal_blocks_by_regime=temporal_blocks,
    )


def _choice(
    rng: np.random.Generator, values: tuple[float, ...], fallback: tuple[float, ...], default: float
) -> float:
    source = values or fallback
    return float(source[int(rng.integers(0, len(source)))]) if source else default


def generate_events(
    calibration: SyntheticCalibration,
    *,
    tick_count: int,
    seed: int,
    start_timestamp_utc: datetime | None = None,
    selection_trace: list[tuple[str, int]] | None = None,
) -> tuple[MarketEvent, ...]:
    if tick_count <= 0:
        raise ValueError("tick count must be positive")
    rng = np.random.default_rng(seed)
    block_rng = np.random.default_rng(seed + 0x4B10)
    all_returns = tuple(
        value for values in calibration.returns_by_regime.values() for value in values
    )
    all_intervals = tuple(
        value for values in calibration.intervals_by_regime.values() for value in values
    )
    all_spreads = tuple(
        value for values in calibration.spreads_by_regime.values() for value in values
    )
    all_volumes = tuple(
        value for values in calibration.volumes_by_regime.values() for value in values
    )
    weighted_interval_mean = sum(
        calibration.regime_frequencies[regime]
        * (
            float(np.mean(calibration.intervals_by_regime[regime]))
            if calibration.intervals_by_regime[regime]
            else calibration.mean_interval_seconds
        )
        for regime in SYNTHETIC_REGIMES
    )
    interval_scale = (
        calibration.mean_interval_seconds / weighted_interval_mean
        if weighted_interval_mean > 0
        else 1.0
    )
    regimes = list(SYNTHETIC_REGIMES)
    frequencies = np.asarray([calibration.regime_frequencies[regime] for regime in regimes])
    frequencies = (
        frequencies / frequencies.sum()
        if frequencies.sum()
        else np.full(len(regimes), 1 / len(regimes))
    )
    regime = regimes[int(rng.choice(len(regimes), p=frequencies))]
    block: TemporalBlock | None = None
    block_index = 0
    previous_price_delta = 0.0
    block_count = sum(
        len(values) for values in calibration.temporal_blocks_by_regime.values()
    )
    price = calibration.initial_price
    timestamp = start_timestamp_utc or calibration.first_timestamp_utc
    if timestamp.tzinfo is None:
        raise ValueError("synthetic start timestamp must be timezone-aware")
    events: list[MarketEvent] = []
    for sequence in range(tick_count):
        blocks = calibration.temporal_blocks_by_regime.get(regime, ())
        if (
            block is None
            or block_index >= len(block[0])
            or not blocks
        ):
            if blocks:
                # Avoid artificial shocks at bootstrap boundaries by selecting
                # among a small random candidate set whose opening move is
                # closest to the previous generated move. The candidate set
                # keeps block diversity while preserving local serial dynamics.
                candidate_count = min(4, len(blocks))
                candidate_indexes = block_rng.integers(
                    0, len(blocks), size=candidate_count
                )
                selected_index = min(
                    (int(index) for index in candidate_indexes),
                    key=lambda index: abs(
                        float(blocks[index][4][0]) - previous_price_delta
                    ),
                )
                block = blocks[selected_index]
                if selection_trace is not None:
                    selection_trace.append((regime, selected_index))
            else:
                block = None
            block_index = 0
        if block is not None and len(block[0]):
            source_return = block[0][block_index]
            source_interval = block[1][block_index]
            source_spread = block[2][block_index]
            source_volume = block[3][block_index]
            source_delta = block[4][block_index]
            block_index += 1
            if not math.isfinite(source_return):
                source_return = _choice(
                    rng, calibration.returns_by_regime[regime], all_returns, 0.0
                )
            if not math.isfinite(source_interval):
                source_interval = _choice(
                    rng, calibration.intervals_by_regime[regime], all_intervals, 0.01
                )
            if not math.isfinite(source_spread):
                source_spread = _choice(
                    rng, calibration.spreads_by_regime[regime], all_spreads, calibration.tick_size
                )
            if not math.isfinite(source_volume):
                source_volume = _choice(
                    rng, calibration.volumes_by_regime[regime], all_volumes, 1.0
                )
            if not math.isfinite(source_delta):
                source_delta = source_return * price
        else:
            source_return = _choice(rng, calibration.returns_by_regime[regime], all_returns, 0.0)
            source_interval = _choice(
                rng, calibration.intervals_by_regime[regime], all_intervals, 0.01
            )
            source_spread = _choice(
                rng, calibration.spreads_by_regime[regime], all_spreads, calibration.tick_size
            )
            source_volume = _choice(
                rng, calibration.volumes_by_regime[regime], all_volumes, 1.0
            )
            source_delta = source_return * price
        # Preserve the sampled direction and local serial dependence while allowing
        # deterministic seeded paths to differ slightly from the source block.
        # A few malformed quote/trade transitions in the real session are many
        # orders of magnitude beyond the observed WIN tick scale. Keep those
        # source anomalies out of synthetic paths while retaining normal tails.
        price_delta = float(
            np.clip(source_delta, -10 * calibration.tick_size, 10 * calibration.tick_size)
        )
        # Real WIN blocks already contain the observed discrete tick dynamics;
        # perturbing them damages serial correlation. Keep perturbation only for
        # degenerate low-entropy fixtures where it is needed for seed diversity.
        if price_delta and block_count <= 5:
            price_delta = float(price_delta * (1.0 + rng.normal(0.0, 0.03)))
        price = max(
            calibration.tick_size,
            round((price + price_delta) / calibration.tick_size) * calibration.tick_size,
        )
        previous_price_delta = price_delta
        spread = max(
            0.0,
            round(
                    source_spread
                / calibration.tick_size
            )
            * calibration.tick_size,
        )
        bid = round((price - spread / 2) / calibration.tick_size) * calibration.tick_size
        ask = max(
            bid,
            round((price + spread / 2) / calibration.tick_size) * calibration.tick_size,
        )
        timestamp = timestamp + timedelta(
            seconds=max(
                0.001,
                (source_interval if source_interval is not None else 0.01) * interval_scale,
            )
        )
        events.append(
            MarketEvent(
                timestamp_utc=timestamp,
                bid=float(bid),
                ask=float(ask),
                last=float(round(price / calibration.tick_size) * calibration.tick_size),
                volume=max(
                    0.0, source_volume if source_volume is not None else 1.0
                ),
                source_sequence=sequence,
                symbol_context=calibration.symbol,
            )
        )
        # A regime transition belongs to a block boundary. Transitioning on every
        # tick while retaining the current block breaks the regime-conditioned
        # temporal contract and makes block selection effectively memoryless.
        if (
            block is None
            or not blocks
            or block_index >= len(block[0])
        ):
            probabilities = np.asarray(
                [calibration.transitions[regime][target] for target in regimes]
            )
            probabilities = (
                probabilities / probabilities.sum() if probabilities.sum() else frequencies
            )
            regime = regimes[int(rng.choice(len(regimes), p=probabilities))]
            block = None
            block_index = 0
    return tuple(events)


def persist_synthetic_session(
    events: Iterable[MarketEvent],
    calibration: SyntheticCalibration,
    *,
    data_dir: str | Path,
    session_id: str,
    seed: int,
) -> RecordingMetadata:
    root = Path(data_dir) / "synthetic"
    metadata = TickRecorder(root).record(
        events, symbol=calibration.symbol, session_id=session_id, origin="SYNTHETIC"
    )
    sidecar = metadata.path.with_suffix(".metadata.json")
    sidecar.write_text(
        json.dumps(
            {
                "schema_version": SYNTHETIC_SESSION_SCHEMA_VERSION,
                "origin": "SYNTHETIC",
                "session_id": metadata.session_id,
                "symbol": metadata.symbol,
                "seed": seed,
                "calibration_schema_version": calibration.schema_version,
                "source_session_id": calibration.source_session_id,
                "tick_count": metadata.tick_count,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return metadata


def validate_generation(
    real_session: str | Path, *, population: int, tick_count: int, seed: int
) -> dict[str, object]:
    if population <= 0 or tick_count <= 0:
        raise ValueError("population and tick count must be positive")
    calibration = calibrate_session(real_session)
    real_profile = profile_session(real_session)
    synthetic_profiles = []
    synthetic_calibrations = []
    with TemporaryDirectory(prefix="sn1per-synthetic-validation-") as temporary:
        for offset in range(population):
            events = generate_events(calibration, tick_count=tick_count, seed=seed + offset)
            path = (
                TickRecorder(temporary)
                .record(
                    events,
                    symbol=calibration.symbol,
                    session_id=f"validation-{offset}",
                    origin="SYNTHETIC",
                )
                .path
            )
            synthetic_profiles.append(profile_session(path))
            synthetic_calibrations.append(calibrate_session(path))

    def mean(profile: dict[str, object], section: str, metric: str) -> float | None:
        value = profile[section][metric]["mean"]
        return float(value) if value is not None else None

    def synthetic_mean(section: str, metric: str) -> float:
        values = [mean(profile, section, metric) for profile in synthetic_profiles]
        return float(np.mean(values))

    def synthetic_stat(section: str, metric: str, statistic: str) -> float | None:
        values = [
            profile[section][metric][statistic]
            for profile in synthetic_profiles
            if profile[section][metric][statistic] is not None
        ]
        return float(np.mean(values)) if values else None

    def synthetic_feature_mean(name: str) -> float | None:
        values = [
            profile["feature_distributions"][name]["mean"]
            for profile in synthetic_profiles
            if profile["feature_distributions"][name]["mean"] is not None
        ]
        return float(np.mean(values)) if values else None

    def synthetic_feature_stat(name: str, statistic: str) -> float | None:
        values = [
            profile["feature_distributions"][name][statistic]
            for profile in synthetic_profiles
            if profile["feature_distributions"][name][statistic] is not None
        ]
        return float(np.mean(values)) if values else None

    feature_names = (
        "price_to_vwap",
        "ema_9_20_spread",
        "ema_9_slope",
        "ema_20_slope",
        "ema_50_slope",
        "vwap_slope_5",
        "momentum_5",
        "tick_imbalance_10",
        "tick_velocity_10",
        "volume_relative_20",
        "realized_volatility_10",
    )

    def label_ratio(profile: dict[str, object], side: str) -> float | None:
        counts = profile["label_counts"][side]
        return float(counts["TP"] / counts["SL"]) if counts["SL"] else None

    def relative_delta(real: float | None, generated: float | None) -> float | None:
        if real is None or generated is None:
            return None
        return abs(generated - real) / max(abs(real), 1e-12)

    def absolute_delta(real: float | None, generated: float | None) -> float | None:
        if real is None or generated is None:
            return None
        return abs(generated - real)

    def profile_scalar(profile: dict[str, object], section: str, metric: str) -> float | None:
        value = profile[section][metric]
        return float(value) if value is not None else None

    def outcome_mean(side: str, profiles: list[dict[str, object]]) -> float | None:
        values = [
            float(profile["time_to_outcome_seconds"][side]["mean"])
            for profile in profiles
            if profile["time_to_outcome_seconds"][side]["mean"] is not None
        ]
        return float(np.mean(values)) if values else None

    def tp_share(profile: dict[str, object], side: str) -> float | None:
        counts = profile["label_counts"][side]
        resolved = counts["TP"] + counts["SL"]
        return float(counts["TP"] / resolved) if resolved else None

    real_ratios = {side: label_ratio(real_profile, side) for side in ("LONG", "SHORT")}
    synthetic_ratios = {
        side: float(np.mean([label_ratio(profile, side) or 0.0 for profile in synthetic_profiles]))
        for side in ("LONG", "SHORT")
    }
    real_time = {
        side: outcome_mean(side, [real_profile]) for side in ("LONG", "SHORT")
    }
    synthetic_time = {
        side: outcome_mean(side, synthetic_profiles) for side in ("LONG", "SHORT")
    }
    real_tp_shares = {side: tp_share(real_profile, side) for side in ("LONG", "SHORT")}
    synthetic_tp_shares = {
        side: float(
            np.mean(
                [
                    share
                    for share in (tp_share(profile, side) for profile in synthetic_profiles)
                    if share is not None
                ]
            )
        )
        if any(tp_share(profile, side) is not None for profile in synthetic_profiles)
        else None
        for side in ("LONG", "SHORT")
    }
    dynamic_deltas = {
        "reversal_ratio": absolute_delta(
            profile_scalar(real_profile, "price_dynamics", "reversal_ratio"),
            float(
                np.mean(
                    [
                        profile_scalar(p, "price_dynamics", "reversal_ratio") or 0
                        for p in synthetic_profiles
                    ]
                )
            ),
        ),
        "return_autocorrelation_lag1": absolute_delta(
            profile_scalar(
                real_profile, "price_dynamics", "robust_return_autocorrelation_lag1"
            ),
            float(
                np.mean(
                    [
                        profile_scalar(
                            p,
                            "price_dynamics",
                            "robust_return_autocorrelation_lag1",
                        )
                        or 0
                        for p in synthetic_profiles
                    ]
                )
            ),
        ),
        "volatility_clustering": absolute_delta(
            profile_scalar(
                real_profile,
                "price_dynamics",
                "robust_volatility_clustering_abs_return_lag1",
            ),
            float(
                np.mean(
                    [
                        profile_scalar(
                            p,
                            "price_dynamics",
                            "robust_volatility_clustering_abs_return_lag1",
                        )
                        or 0
                        for p in synthetic_profiles
                    ]
                )
            ),
        ),
    }
    time_ratios = {
        side: (
            synthetic_time[side] / real_time[side]
            if real_time[side] and synthetic_time[side]
            else None
        )
        for side in ("LONG", "SHORT")
    }
    tp_share_deltas = {
        side: relative_delta(real_tp_shares[side], synthetic_tp_shares[side])
        for side in ("LONG", "SHORT")
    }
    feature_distribution_deltas = {}
    for name in feature_names:
        real_stats = real_profile["feature_distributions"][name]
        generated_mean = synthetic_feature_mean(name)
        generated_std = synthetic_feature_stat(name, "std")
        real_mean = real_stats["mean"]
        real_std = real_stats["std"]
        feature_distribution_deltas[name] = {
            "standardized_mean_delta": (
                abs(generated_mean - real_mean) / max(abs(real_std), 1e-12)
                if generated_mean is not None and real_mean is not None and real_std is not None
                else None
            ),
            "std_relative_delta": relative_delta(real_std, generated_std),
        }
    finite_feature_scores = [
        value
        for metrics in feature_distribution_deltas.values()
        for value in metrics.values()
        if value is not None
    ]
    synthetic_regime_frequencies = {
        regime: float(
            np.mean([item.regime_frequencies[regime] for item in synthetic_calibrations])
        )
        for regime in SYNTHETIC_REGIMES
    }
    regime_frequency_delta = max(
        abs(calibration.regime_frequencies[regime] - synthetic_regime_frequencies[regime])
        for regime in SYNTHETIC_REGIMES
    )
    synthetic_generator_ready = (
        all(value is not None and value <= 0.50 for value in dynamic_deltas.values())
        and all(value is not None and 0.5 <= value <= 2.0 for value in time_ratios.values())
        and all(value is not None and value <= 0.50 for value in tp_share_deltas.values())
        and (not finite_feature_scores or float(np.mean(finite_feature_scores)) <= 0.75)
        and regime_frequency_delta <= 0.10
    )

    def average_regime_map(attribute: str) -> dict[str, float]:
        return {
            regime: float(
                np.mean([getattr(item, attribute)[regime] for item in synthetic_calibrations])
            )
            for regime in SYNTHETIC_REGIMES
        }

    def average_duration_map() -> dict[str, dict[str, float | int | None]]:
        return {
            regime: {
                metric: (
                    float(
                        np.mean(
                            [
                                getattr(item, "regime_durations")[regime][metric]
                                for item in synthetic_calibrations
                                if getattr(item, "regime_durations")[regime][metric] is not None
                            ]
                        )
                    )
                    if any(
                        getattr(item, "regime_durations")[regime][metric] is not None
                        for item in synthetic_calibrations
                    )
                    else None
                )
                for metric in ("count", "min", "max", "mean", "std")
            }
            for regime in SYNTHETIC_REGIMES
        }

    average_transitions = {
        regime: {
            target: float(
                np.mean(
                    [item.transitions[regime][target] for item in synthetic_calibrations]
                )
            )
            for target in SYNTHETIC_REGIMES
        }
        for regime in SYNTHETIC_REGIMES
    }

    return {
        "schema_version": SYNTHETIC_SESSION_SCHEMA_VERSION,
        "population": population,
        "ticks_per_session": tick_count,
        "seed": seed,
        "real_session_id": calibration.source_session_id,
        "real": {
            "tick_returns_mean": mean(real_profile, "price_dynamics", "tick_returns"),
            "spread_mean": mean(real_profile, "raw", "spread"),
            "volume_mean": mean(real_profile, "raw", "volume"),
            "tick_interval_mean": mean(real_profile, "raw", "tick_intervals_seconds"),
            "tick_interval_std": real_profile["raw"]["tick_intervals_seconds"]["std"],
            "reversal_ratio": real_profile["price_dynamics"]["reversal_ratio"],
            "volatility_clustering": real_profile["price_dynamics"][
                "volatility_clustering_abs_return_lag1"
            ],
            "robust_volatility_clustering": real_profile["price_dynamics"][
                "robust_volatility_clustering_abs_return_lag1"
            ],
            "return_autocorrelation_lag1": real_profile["price_dynamics"][
                "return_autocorrelation_lag1"
            ],
            "robust_return_autocorrelation_lag1": real_profile["price_dynamics"][
                "robust_return_autocorrelation_lag1"
            ],
            "realized_volatility_distribution": real_profile["price_dynamics"][
                "realized_volatility_log_return"
            ],
            "feature_distributions": real_profile["feature_distributions"],
            "label_counts": real_profile["label_counts"],
            "time_to_outcome_seconds": real_profile["time_to_outcome_seconds"],
            "regime_frequencies": calibration.regime_frequencies,
            "regime_durations": calibration.regime_durations,
            "transitions": calibration.transitions,
        },
        "synthetic": {
            "tick_returns_mean": synthetic_mean("price_dynamics", "tick_returns"),
            "spread_mean": synthetic_mean("raw", "spread"),
            "volume_mean": synthetic_mean("raw", "volume"),
            "tick_interval_mean": synthetic_mean("raw", "tick_intervals_seconds"),
            "tick_interval_std": float(
                np.mean(
                    [
                        profile["raw"]["tick_intervals_seconds"]["std"] or 0
                        for profile in synthetic_profiles
                    ]
                )
            ),
            "reversal_ratio": float(
                np.mean(
                    [
                        profile["price_dynamics"]["reversal_ratio"] or 0
                        for profile in synthetic_profiles
                    ]
                )
            ),
            "volatility_clustering": float(
                np.mean(
                    [
                        profile["price_dynamics"]["volatility_clustering_abs_return_lag1"] or 0
                        for profile in synthetic_profiles
                    ]
                )
            ),
            "robust_return_autocorrelation_lag1": float(
                np.mean(
                    [
                        profile["price_dynamics"]["robust_return_autocorrelation_lag1"] or 0
                        for profile in synthetic_profiles
                    ]
                )
            ),
            "robust_volatility_clustering": float(
                np.mean(
                    [
                        profile["price_dynamics"][
                            "robust_volatility_clustering_abs_return_lag1"
                        ]
                        or 0
                        for profile in synthetic_profiles
                    ]
                )
            ),
            "realized_volatility_distribution": {
                "mean": synthetic_stat(
                    "price_dynamics", "realized_volatility_log_return", "mean"
                ),
                "std": synthetic_stat(
                    "price_dynamics", "realized_volatility_log_return", "std"
                ),
            },
            "feature_distributions": [
                profile["feature_distributions"] for profile in synthetic_profiles
            ],
            "label_counts": [profile["label_counts"] for profile in synthetic_profiles],
            "time_to_outcome_seconds": [
                profile["time_to_outcome_seconds"] for profile in synthetic_profiles
            ],
            "regime_frequencies": average_regime_map("regime_frequencies"),
            "regime_durations": average_duration_map(),
            "transitions": average_transitions,
        },
        "fidelity": {
            "dynamic_absolute_delta": dynamic_deltas,
            "time_to_outcome": {
                side: {
                    "real_mean_seconds": real_time[side],
                    "synthetic_mean_seconds": synthetic_time[side],
                    "ratio": time_ratios[side],
                }
                for side in ("LONG", "SHORT")
            },
            "tp_share": {
                side: {
                    "real": real_tp_shares[side],
                    "synthetic": synthetic_tp_shares[side],
                    "relative_delta": tp_share_deltas[side],
                }
                for side in ("LONG", "SHORT")
            },
            "raw_mean_relative_delta": {
                "tick_returns": relative_delta(
                    mean(real_profile, "price_dynamics", "tick_returns"),
                    synthetic_mean("price_dynamics", "tick_returns"),
                ),
                "spread": relative_delta(
                    mean(real_profile, "raw", "spread"), synthetic_mean("raw", "spread")
                ),
                "volume": relative_delta(
                    mean(real_profile, "raw", "volume"), synthetic_mean("raw", "volume")
                ),
            },
            "feature_distribution_delta": feature_distribution_deltas,
            "regime_frequency_max_absolute_delta": regime_frequency_delta,
            "feature_mean_relative_delta": {
                name: relative_delta(
                    real_profile["feature_distributions"][name]["mean"],
                    synthetic_feature_mean(name),
                )
                for name in feature_names
            },
            "label_tp_sl_ratio": {
                side: {
                    "real": real_ratios[side],
                    "synthetic": synthetic_ratios[side],
                    "relative_delta": relative_delta(real_ratios[side], synthetic_ratios[side]),
                }
                for side in ("LONG", "SHORT")
            },
        },
        "synthetic_generator_ready": synthetic_generator_ready,
    }
