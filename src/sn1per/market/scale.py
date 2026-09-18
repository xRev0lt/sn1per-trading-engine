"""Bounded scale study for calibrated synthetic market sessions."""

from __future__ import annotations

import hashlib
import math
import time
import tracemalloc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import numpy as np

from ..context import build_context_graph
from ..features.schema import FEATURE_NAMES
from ..labels import process_recorded_session_labels
from .profile import profile_session
from .recorder import TickRecorder
from .synthetic import (
    SYNTHETIC_REGIMES,
    SyntheticCalibration,
    _regimes,
    calibrate_session,
    generate_events,
)

SCALE_STUDY_SCHEMA_VERSION = "synthetic-scale-study-v1"
DEFAULT_SCALE_POINTS = (25, 100, 500, 1000, 2000, 5000)
_FEATURES = FEATURE_NAMES
_SEQUENCE_WINDOW = 32
_FAST_NEAR_DUPLICATE_THRESHOLD = 0.9995
_WORKER_CALIBRATION: SyntheticCalibration | None = None
_WORKER_SOURCE_SIGNATURES: set[tuple[tuple[float, ...], ...]] | None = None
_WORKER_REFERENCE_FEATURES: dict[str, tuple[float | None, float | None]] | None = None
_WORKER_GENERATION_CALIBRATION: SyntheticCalibration | None = None
_WORKER_GENERATION_SOURCE_SIGNATURES: set[tuple[tuple[float, ...], ...]] | None = None


@dataclass(slots=True)
class _Moments:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        if not math.isfinite(value):
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def merge(self, summary: dict[str, object]) -> None:
        """Merge a finite count/mean/std summary without retaining observations."""
        count = int(summary.get("count", 0) or 0)
        mean = summary.get("mean")
        std = summary.get("std")
        if count <= 0 or mean is None or not math.isfinite(float(mean)):
            return
        other_m2 = (
            (count - 1) * float(std) ** 2
            if count > 1 and std is not None and math.isfinite(float(std))
            else 0.0
        )
        if not self.count:
            self.count = count
            self.mean = float(mean)
            self.m2 = other_m2
            return
        total = self.count + count
        delta = float(mean) - self.mean
        self.m2 += other_m2 + delta * delta * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def result(self) -> dict[str, float | int | None]:
        return {
            "count": self.count,
            "mean": self.mean if self.count else None,
            "std": math.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else None,
        }


class _HyperLogLog:
    def __init__(self, registers: int = 256) -> None:
        self.registers = registers
        self.values = np.zeros(registers, dtype=np.uint8)

    def add(self, value: str) -> None:
        digest = hashlib.sha256(value.encode()).digest()
        index = int.from_bytes(digest[:2], "big") % self.registers
        remainder = int.from_bytes(digest[2:], "big")
        rank = 241 - remainder.bit_length() if remainder else 241
        self.values[index] = max(self.values[index], rank)

    def estimate(self) -> float:
        m = float(self.registers)
        alpha = 0.709 if self.registers == 256 else 0.673
        estimate = alpha * m * m / float(np.sum(2.0 ** (-self.values.astype(np.float64))))
        zeros = int(np.sum(self.values == 0))
        if estimate <= 2.5 * m and zeros:
            estimate = m * math.log(m / zeros)
        return float(estimate)

    def merge(self, other: "_HyperLogLog") -> None:
        self.values = np.maximum(self.values, other.values)


@dataclass(slots=True)
class _StudyState:
    sessions: int = 0
    ticks: int = 0
    feature_ready: int = 0
    supervised: dict[str, int] = field(default_factory=lambda: {"LONG": 0, "SHORT": 0})
    outcome_times: dict[str, _Moments] = field(default_factory=dict)
    labels: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            side: {outcome: 0 for outcome in ("TP", "SL", "UNRESOLVED", "AMBIGUOUS")}
            for side in ("LONG", "SHORT")
        }
    )
    metrics: dict[str, _Moments] = field(default_factory=dict)
    feature_moments: dict[str, _Moments] = field(default_factory=dict)
    context_sketch: _HyperLogLog = field(default_factory=_HyperLogLog)
    feature_bins: set[tuple[int, ...]] = field(default_factory=set)
    regime_sequences: set[str] = field(default_factory=set)
    session_hashes: set[str] = field(default_factory=set)
    source_subsequence_hits: int = 0
    source_subsequence_total: int = 0
    similarity: _Moments = field(default_factory=_Moments)
    near_duplicates: int = 0
    exact_duplicates: int = 0
    session_signatures: list[np.ndarray] = field(default_factory=list)
    regime_frequencies: dict[str, _Moments] = field(default_factory=dict)
    regime_durations: dict[str, _Moments] = field(default_factory=dict)
    transitions: dict[str, dict[str, _Moments]] = field(default_factory=dict)
    block_selections: Counter[tuple[str, int]] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self.metrics = {name: _Moments() for name in (
            "reversal_ratio",
            "return_autocorrelation_lag1",
            "volatility_clustering_abs_return_lag1",
            "robust_return_autocorrelation_lag1",
            "robust_volatility_clustering_abs_return_lag1",
            "tick_interval_mean",
            "spread_mean",
            "volume_mean",
            "realized_volatility_mean",
        )}
        self.outcome_times = {side: _Moments() for side in ("LONG", "SHORT")}
        self.feature_moments = {name: _Moments() for name in _FEATURES}
        self.regime_frequencies = {name: _Moments() for name in SYNTHETIC_REGIMES}
        self.regime_durations = {name: _Moments() for name in SYNTHETIC_REGIMES}
        self.transitions = {
            source: {target: _Moments() for target in SYNTHETIC_REGIMES}
            for source in SYNTHETIC_REGIMES
        }


@dataclass(slots=True)
class _FastState:
    sessions: int = 0
    ticks: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    session_hashes: set[str] = field(default_factory=set)
    session_signatures: list[np.ndarray] = field(default_factory=list)
    similarity: _Moments = field(default_factory=_Moments)
    fingerprint_sketch: _HyperLogLog = field(default_factory=_HyperLogLog)
    feature_bins: set[tuple[int, ...]] = field(default_factory=set)
    regime_sequences: set[str] = field(default_factory=set)
    path_moments: dict[str, _Moments] = field(default_factory=dict)
    block_selections: Counter[tuple[str, int]] = field(default_factory=Counter)
    source_subsequence_hits: int = 0
    source_subsequence_total: int = 0

    def __post_init__(self) -> None:
        self.path_moments = {
            name: _Moments()
            for name in (
                "return_mean",
                "return_std",
                "absolute_return_mean",
                "return_autocorrelation",
                "reversal_ratio",
                "interval_mean",
                "spread_mean",
                "volume_mean",
                "path_range_ticks",
            )
        }


def _mean(profile: dict[str, object], section: str, metric: str) -> float | None:
    value = profile[section][metric]["mean"]
    return float(value) if value is not None else None


def _stat(values: Iterable[float]) -> dict[str, float | int | None]:
    moments = _Moments()
    minimum = math.inf
    maximum = -math.inf
    for value in values:
        if not math.isfinite(float(value)):
            continue
        numeric = float(value)
        moments.add(numeric)
        minimum = min(minimum, numeric)
        maximum = max(maximum, numeric)
    result = moments.result()
    result["min"] = minimum if moments.count else None
    result["max"] = maximum if moments.count else None
    return result


def _lightweight_profile(path: str | Path) -> tuple[dict[str, object], object]:
    """Process one generated session once through production features and labels."""
    labeled = process_recorded_session_labels(path)
    events = labeled.events
    snapshots = labeled.snapshots
    prices = np.asarray(
        [
            event.last
            if math.isfinite(event.last) and event.last > 0
            else (event.bid + event.ask) / 2
            for event in events
        ],
        dtype=np.float64,
    )
    prices = np.where(np.isfinite(prices) & (prices > 0), prices, np.nan)
    deltas = np.diff(prices)
    returns = np.divide(
        deltas,
        prices[:-1],
        out=np.full(len(deltas), np.nan),
        where=np.isfinite(prices[:-1]) & (prices[:-1] > 0),
    )
    log_returns = np.log1p(returns[np.isfinite(returns)])
    observed = np.abs(deltas[np.isfinite(deltas) & (deltas != 0)])
    tick = float(np.min(observed)) if len(observed) else 1.0
    robust_returns = np.log1p(
        np.clip(deltas, -10 * tick, 10 * tick) / prices[:-1]
    )
    robust_returns = robust_returns[np.isfinite(robust_returns)]
    intervals = np.diff(
        np.asarray([event.timestamp_utc.timestamp() for event in events], dtype=np.float64)
    )
    spreads = np.asarray(
        [event.ask - event.bid for event in events if event.ask >= event.bid],
        dtype=np.float64,
    )
    ready = [
        snapshot
        for snapshot in snapshots
        if set(FEATURE_NAMES).issubset(snapshot.numeric_features)
    ]
    feature_distributions = {}
    for name in FEATURE_NAMES:
        feature_distributions[name] = _stat(
            snapshot.numeric_features[name] for snapshot in ready
        )
    labels = {
        side: {outcome: 0 for outcome in ("TP", "SL", "UNRESOLVED", "AMBIGUOUS")}
        for side in ("LONG", "SHORT")
    }
    times = {side: [] for side in ("LONG", "SHORT")}
    for label in labeled.labels.labels:
        side = label.side.value
        labels[side][label.outcome.value] += 1
        if label.time_to_outcome_seconds is not None:
            times[side].append(label.time_to_outcome_seconds)
    robust_ac = (
        float(np.corrcoef(robust_returns[:-1], robust_returns[1:])[0, 1])
        if len(robust_returns) > 2 and np.std(robust_returns) > 0
        else None
    )
    absolute = np.abs(robust_returns)
    robust_cluster = (
        float(np.corrcoef(absolute[:-1], absolute[1:])[0, 1])
        if len(absolute) > 2 and np.std(absolute) > 0
        else None
    )
    raw_ac = (
        float(np.corrcoef(log_returns[:-1], log_returns[1:])[0, 1])
        if len(log_returns) > 2 and np.std(log_returns) > 0
        else None
    )
    raw_absolute = np.abs(log_returns)
    raw_cluster = (
        float(np.corrcoef(raw_absolute[:-1], raw_absolute[1:])[0, 1])
        if len(raw_absolute) > 2 and np.std(raw_absolute) > 0
        else None
    )
    reversal = (
        float(np.mean(np.sign(returns[1:]) == -np.sign(returns[:-1])))
        if len(returns) > 1
        else None
    )
    profile = {
        "tick_count": len(events),
        "feature_ready_snapshot_count": len(ready),
        "raw": {
            "tick_intervals_seconds": _stat(intervals),
            "spread": _stat(spreads),
            "volume": _stat(event.volume for event in events),
        },
        "price_dynamics": {
            "reversal_ratio": reversal,
            "return_autocorrelation_lag1": raw_ac,
            "volatility_clustering_abs_return_lag1": raw_cluster,
            "robust_return_autocorrelation_lag1": robust_ac,
            "robust_volatility_clustering_abs_return_lag1": robust_cluster,
            "realized_volatility_log_return": _stat(log_returns),
        },
        "feature_distributions": feature_distributions,
        "label_counts": labels,
        "supervised_examples": {
            side: labels[side]["TP"] + labels[side]["SL"] for side in ("LONG", "SHORT")
        },
        "time_to_outcome_seconds": {
            side: _stat(times[side]) for side in ("LONG", "SHORT")
        },
    }
    return profile, labeled


def _event_regime_stats(
    events: tuple,
) -> tuple[
    tuple[tuple[str, int], ...],
    dict[str, float],
    dict[str, dict[str, float | None]],
    dict[str, dict[str, float]],
]:
    prices = np.asarray([event.last for event in events], dtype=np.float64)
    deltas = np.diff(prices)
    observed = np.abs(deltas[np.isfinite(deltas) & (deltas != 0)])
    tick = float(np.min(observed)) if len(observed) else 1.0
    safe_returns = np.divide(
        np.clip(deltas, -10 * tick, 10 * tick),
        prices[:-1],
        out=np.full(len(deltas), np.nan),
        where=np.isfinite(prices[:-1]) & (prices[:-1] != 0),
    )
    returns = np.log1p(safe_returns)
    regimes = _regimes(returns)
    total = max(1, len(regimes))
    frequencies = {
        regime: float(np.sum(regimes == regime) / total) for regime in SYNTHETIC_REGIMES
    }
    runs = np.split(regimes, np.where(regimes[1:] != regimes[:-1])[0] + 1)
    durations = {regime: [] for regime in SYNTHETIC_REGIMES}
    for run in runs:
        if len(run):
            durations[str(run[0])].append(len(run))
    duration_stats = {
        regime: {"mean": float(np.mean(values)) if values else None}
        for regime, values in durations.items()
    }
    counts = {
        source: {target: 0 for target in SYNTHETIC_REGIMES}
        for source in SYNTHETIC_REGIMES
    }
    for source, target in zip(regimes[:-1], regimes[1:]):
        counts[str(source)][str(target)] += 1
    transitions = {}
    for source in SYNTHETIC_REGIMES:
        row_total = sum(counts[source].values())
        transitions[source] = {
            target: counts[source][target] / row_total if row_total else frequencies[target]
            for target in SYNTHETIC_REGIMES
        }
    return (
        tuple((str(run[0]), len(run)) for run in runs if len(run)),
        frequencies,
        duration_stats,
        transitions,
    )


def _fast_session_signature(
    events: tuple, calibration: SyntheticCalibration, regime_frequencies: dict[str, float]
) -> tuple[np.ndarray, dict[str, float], str]:
    prices = np.asarray([event.last for event in events], dtype=np.float64)
    deltas = np.diff(prices)
    observed = np.abs(deltas[np.isfinite(deltas) & (deltas != 0)])
    tick = float(np.min(observed)) if len(observed) else calibration.tick_size
    safe_returns = np.divide(
        np.clip(deltas, -10 * tick, 10 * tick),
        prices[:-1],
        out=np.full(len(deltas), np.nan),
        where=np.isfinite(prices[:-1]) & (prices[:-1] != 0),
    )
    returns = np.log1p(safe_returns)
    returns = returns[np.isfinite(returns)]
    intervals = np.diff(
        np.asarray([event.timestamp_utc.timestamp() for event in events], dtype=np.float64)
    )
    spreads = np.asarray([event.ask - event.bid for event in events], dtype=np.float64)
    volumes = np.asarray([event.volume for event in events], dtype=np.float64)
    autocorrelation = (
        float(np.corrcoef(returns[:-1], returns[1:])[0, 1])
        if len(returns) > 2 and np.std(returns) > 0
        else 0.0
    )
    reversal = (
        float(np.mean(np.sign(deltas[1:]) == -np.sign(deltas[:-1])))
        if len(deltas) > 1
        else 0.0
    )
    stats = {
        "return_mean": float(np.mean(returns)) if len(returns) else 0.0,
        "return_std": float(np.std(returns)) if len(returns) else 0.0,
        "absolute_return_mean": float(np.mean(np.abs(returns))) if len(returns) else 0.0,
        "return_autocorrelation": autocorrelation,
        "reversal_ratio": reversal,
        "interval_mean": float(np.mean(intervals)) if len(intervals) else 0.0,
        "spread_mean": float(np.mean(spreads)) if len(spreads) else 0.0,
        "volume_mean": float(np.mean(volumes)) if len(volumes) else 0.0,
        "path_range_ticks": (
            float((np.max(prices) - np.min(prices)) / max(calibration.tick_size, 1e-12))
            if len(prices)
            else 0.0
        ),
    }
    base_vector = np.asarray(
        [
            stats["return_mean"] / max(abs(calibration.mean_log_return), 1e-8),
            stats["return_std"] / max(abs(calibration.mean_log_return), 1e-8),
            stats["absolute_return_mean"] / max(abs(calibration.mean_log_return), 1e-8),
            stats["return_autocorrelation"],
            stats["reversal_ratio"],
            stats["interval_mean"] / max(calibration.mean_interval_seconds, 1e-8),
            stats["spread_mean"] / max(calibration.tick_size, 1e-8),
            stats["volume_mean"] / max(float(np.mean(volumes)) if len(volumes) else 1.0, 1e-8),
            stats["path_range_ticks"] / max(float(len(events)), 1.0),
            *(regime_frequencies[name] for name in SYNTHETIC_REGIMES),
        ],
        dtype=np.float64,
    )
    path_sample_count = min(64, max(1, len(deltas)))
    sample_indexes = np.linspace(0, max(0, len(deltas) - 1), path_sample_count, dtype=np.int64)
    mean_volume = max(float(np.mean(volumes)) if len(volumes) else 1.0, 1e-8)
    path_vector = np.column_stack(
        (
            deltas[sample_indexes] / max(tick, 1e-8),
            intervals[sample_indexes] / max(calibration.mean_interval_seconds, 1e-8),
            spreads[sample_indexes] / max(calibration.tick_size, 1e-8),
            volumes[sample_indexes] / mean_volume,
        )
    ).reshape(-1)
    vector = np.concatenate((base_vector, np.clip(path_vector, -32.0, 32.0)))
    norm = float(np.linalg.norm(vector))
    event_array = np.asarray(
        [(event.bid, event.ask, event.last, event.volume) for event in events],
        dtype=np.float64,
    )
    digest = hashlib.sha256(event_array.tobytes()).hexdigest()
    return (vector / norm if norm else vector), stats, digest


def _fast_consume(
    state: _FastState,
    events: tuple,
    calibration: SyntheticCalibration,
    source_signatures: set[tuple[tuple[float, ...], ...]],
    selection_trace: Iterable[tuple[str, int]],
) -> None:
    state.sessions += 1
    state.ticks += len(events)
    regime_stats = _event_regime_stats(events)
    sequence, frequencies, _, _ = regime_stats
    state.regime_sequences.add(_sequence_hash(sequence))
    signature, stats, exact_digest = _fast_session_signature(
        events, calibration, frequencies
    )
    for name, value in stats.items():
        state.path_moments[name].add(value)
    fingerprint = hashlib.sha256(
        np.round(signature, 6).tobytes()
    ).hexdigest()
    state.fingerprint_sketch.add(fingerprint)
    if exact_digest in state.session_hashes:
        state.exact_duplicates += 1
    state.session_hashes.add(exact_digest)
    for previous in state.session_signatures:
        similarity = _signature_similarity(signature, previous)
        state.similarity.add(similarity)
        if similarity >= _FAST_NEAR_DUPLICATE_THRESHOLD:
            state.near_duplicates += 1
    if len(state.session_signatures) < 256:
        state.session_signatures.append(signature)
    state.feature_bins.add(
        tuple(
            int(np.clip(round(stats[name] / scale), -32, 32))
            for name, scale in (
                ("return_std", 1e-5),
                ("absolute_return_mean", 1e-5),
                ("reversal_ratio", 0.05),
                ("path_range_ticks", 10.0),
            )
        )
    )
    for window in _event_window_signatures(events, calibration, limit=32):
        state.source_subsequence_total += 1
        if window in source_signatures:
            state.source_subsequence_hits += 1
    state.block_selections.update(selection_trace)


def _merge_fast_state(target: _FastState, source: _FastState) -> None:
    """Merge compact per-session fast results in deterministic submission order."""
    target.sessions += source.sessions
    target.ticks += source.ticks
    target.exact_duplicates += sum(
        1 for fingerprint in source.session_hashes if fingerprint in target.session_hashes
    )
    target.session_hashes.update(source.session_hashes)
    target.fingerprint_sketch.merge(source.fingerprint_sketch)
    target.feature_bins.update(source.feature_bins)
    target.regime_sequences.update(source.regime_sequences)
    target.source_subsequence_hits += source.source_subsequence_hits
    target.source_subsequence_total += source.source_subsequence_total
    target.block_selections.update(source.block_selections)
    for name in target.path_moments:
        target.path_moments[name].merge(source.path_moments[name].result())
    for signature in source.session_signatures:
        for previous in target.session_signatures:
            similarity = _signature_similarity(signature, previous)
            target.similarity.add(similarity)
            if similarity >= _FAST_NEAR_DUPLICATE_THRESHOLD:
                target.near_duplicates += 1
        if len(target.session_signatures) < 256:
            target.session_signatures.append(signature)


def _initialize_generation_worker(real_session: str) -> None:
    global _WORKER_GENERATION_CALIBRATION, _WORKER_GENERATION_SOURCE_SIGNATURES
    _WORKER_GENERATION_CALIBRATION = calibrate_session(real_session)
    _WORKER_GENERATION_SOURCE_SIGNATURES = _source_window_signatures(
        _WORKER_GENERATION_CALIBRATION
    )


def _generate_fast_worker(
    task: tuple[int, int, int, bool]
) -> tuple[int, _FastState, tuple | None, tuple[tuple[str, int], ...]]:
    if (
        _WORKER_GENERATION_CALIBRATION is None
        or _WORKER_GENERATION_SOURCE_SIGNATURES is None
    ):
        raise RuntimeError("generation worker was not initialized")
    offset, tick_count, seed, retain_events = task
    trace: list[tuple[str, int]] = []
    events = generate_events(
        _WORKER_GENERATION_CALIBRATION,
        tick_count=tick_count,
        seed=seed,
        selection_trace=trace,
    )
    local = _FastState()
    _fast_consume(
        local,
        events,
        _WORKER_GENERATION_CALIBRATION,
        _WORKER_GENERATION_SOURCE_SIGNATURES,
        tuple(trace),
    )
    return offset, local, events if retain_events else None, tuple(trace)


def _fast_summary(
    state: _FastState, previous: dict[str, object] | None, calibration: SyntheticCalibration
) -> dict[str, object]:
    context_count = state.fingerprint_sketch.estimate()
    patterns = len(state.regime_sequences)
    feature_coverage = len(state.feature_bins)
    previous_contexts = (
        float(previous["unique_fingerprint_estimate"]) if previous else context_count
    )
    previous_patterns = int(previous["regime_sequence_count"]) if previous else patterns
    previous_coverage = int(previous["feature_proxy_bin_count"]) if previous else feature_coverage
    path_dispersion = {
        name: moments.result() for name, moments in state.path_moments.items()
    }
    previous_dispersion = previous.get("path_dispersion", {}) if previous else {}
    path_dispersion_gain = {
        name: (
            max(
                0.0,
                float(value["std"] or 0.0)
                - float(previous_dispersion.get(name, {}).get("std") or 0.0),
            )
            / max(abs(float(value["std"] or 0.0)), 1e-12)
        )
        for name, value in path_dispersion.items()
    }
    block_counts = dict(state.block_selections)
    ordered_blocks = sorted(
        (
            {"regime": regime, "block_index": index, "selections": count}
            for (regime, index), count in block_counts.items()
        ),
        key=lambda item: (-item["selections"], item["regime"], item["block_index"]),
    )
    selection_count = sum(block_counts.values())
    return {
        "sessions": state.sessions,
        "ticks": state.ticks,
        "unique_fingerprint_estimate": context_count,
        "regime_sequence_count": patterns,
        "feature_proxy_bin_count": feature_coverage,
        "path_dispersion": path_dispersion,
        "exact_duplicate_session_rate": state.exact_duplicates / max(1, state.sessions),
        "near_duplicate_session_rate": state.near_duplicates / max(1, state.similarity.count),
        "cross_session_similarity": state.similarity.result(),
        "source_subsequence_reuse_rate": state.source_subsequence_hits
        / max(1, state.source_subsequence_total),
        "source_block_reuse": {
            "available_source_blocks": sum(
                len(blocks) for blocks in calibration.temporal_blocks_by_regime.values()
            ),
            "effective_unique_blocks": len(block_counts),
            "selection_count": selection_count,
            "reuse_distribution": _stat(block_counts.values()),
            "most_reused_blocks": ordered_blocks[:10],
            "top_10_selection_share": (
                sum(item["selections"] for item in ordered_blocks[:10]) / selection_count
                if selection_count
                else 0.0
            ),
        },
        "marginal_gain": {
            "new_fingerprint_rate": max(0.0, context_count - previous_contexts)
            / max(1.0, context_count),
            "regime_sequence_rate": (patterns - previous_patterns) / max(1, patterns),
            "feature_proxy_coverage_rate": max(0, feature_coverage - previous_coverage)
            / max(1, feature_coverage),
            "path_dispersion_gain": path_dispersion_gain,
        },
    }


def _sequence_hash(signature: tuple[tuple[str, int], ...]) -> str:
    return hashlib.sha256(repr(signature).encode()).hexdigest()[:20]


def _source_window_signatures(
    calibration: SyntheticCalibration,
) -> set[tuple[tuple[float, ...], ...]]:
    signatures: set[tuple[tuple[float, ...], ...]] = set()
    for blocks in calibration.temporal_blocks_by_regime.values():
        for block in blocks:
            if len(block[0]) < _SEQUENCE_WINDOW:
                continue
            rows = tuple(
                (
                    round(block[4][index] / calibration.tick_size, 4),
                    round(block[1][index] / calibration.mean_interval_seconds, 4)
                    if calibration.mean_interval_seconds
                    else 0.0,
                    round(block[2][index] / calibration.tick_size, 4)
                    if math.isfinite(block[2][index])
                    else 0.0,
                    round(block[3][index], 4) if math.isfinite(block[3][index]) else 0.0,
                )
                for index in range(_SEQUENCE_WINDOW)
            )
            signatures.add(rows)
    return signatures


def _event_window_signatures(
    events: tuple, calibration: SyntheticCalibration, *, limit: int | None = None
) -> Iterable[tuple[tuple[float, ...], ...]]:
    if len(events) < _SEQUENCE_WINDOW + 1:
        return ()
    rows = []
    for index, event in enumerate(events):
        previous = events[index - 1] if index else None
        interval = (
            (event.timestamp_utc - previous.timestamp_utc).total_seconds()
            if previous is not None
            else 0.0
        )
        rows.append(
            (
                round(
                    (event.last - (previous.last if previous else event.last))
                    / calibration.tick_size,
                    4,
                ),
                round(interval / calibration.mean_interval_seconds, 4)
                if calibration.mean_interval_seconds
                else 0.0,
                round((event.ask - event.bid) / calibration.tick_size, 4),
                round(event.volume, 4),
            )
        )
    available = len(rows) - _SEQUENCE_WINDOW + 1
    starts = range(available)
    if limit is not None and available > limit:
        starts = (int(value) for value in np.linspace(0, available - 1, limit))
    return tuple(tuple(rows[start : start + _SEQUENCE_WINDOW]) for start in starts)


def _profile_signature(
    profile: dict[str, object],
    regime_frequencies: dict[str, float],
    reference_features: dict[str, tuple[float | None, float | None]],
) -> np.ndarray:
    values = []
    for name in _FEATURES:
        generated = profile["feature_distributions"][name]
        generated_mean = generated["mean"]
        generated_std = generated["std"]
        reference_mean, reference_std = reference_features[name]
        mean_scale = max(
            abs(reference_std or 0.0), abs(reference_mean or 0.0) * 0.01, 1e-8
        )
        std_scale = max(abs(reference_std or 0.0), 1e-8)
        values.append(
            (float(generated_mean) - float(reference_mean)) / mean_scale
            if generated_mean is not None and reference_mean is not None
            else 0.0
        )
        values.append(
            (float(generated_std) - float(reference_std)) / std_scale
            if generated_std is not None and reference_std is not None
            else 0.0
        )
    values.extend((regime_frequencies[name] - 0.2) * 5.0 for name in SYNTHETIC_REGIMES)
    vector = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def _signature_similarity(first: np.ndarray, second: np.ndarray) -> float:
    distance = float(np.linalg.norm(first - second))
    return math.exp(-0.25 * distance)


def _consume(
    state: _StudyState,
    profile: dict[str, object],
    snapshots: Iterable,
    session_id: str,
    events: tuple,
    regime_stats: tuple,
    source_calibration: SyntheticCalibration,
    source_signatures: set[tuple[tuple[float, ...], ...]],
    selection_trace: Iterable[tuple[str, int]],
    reference_features: dict[str, tuple[float | None, float | None]],
) -> None:
    state.sessions += 1
    state.ticks += int(profile["tick_count"])
    state.feature_ready += int(profile["feature_ready_snapshot_count"])
    for side in ("LONG", "SHORT"):
        state.supervised[side] += int(profile["supervised_examples"][side])
        state.outcome_times[side].merge(profile["time_to_outcome_seconds"][side])
        for outcome, count in profile["label_counts"][side].items():
            state.labels[side][outcome] += int(count)
    for name in state.metrics:
        if name == "tick_interval_mean":
            value = _mean(profile, "raw", "tick_intervals_seconds")
        elif name == "spread_mean":
            value = _mean(profile, "raw", "spread")
        elif name == "volume_mean":
            value = _mean(profile, "raw", "volume")
        elif name == "realized_volatility_mean":
            value = _mean(profile, "price_dynamics", "realized_volatility_log_return")
        else:
            value = profile["price_dynamics"][name]
        if value is not None:
            state.metrics[name].add(float(value))
    for snapshot in snapshots:
        for name in _FEATURES:
            value = snapshot.numeric_features.get(name)
            if value is not None:
                state.feature_moments[name].add(float(value))
        values = snapshot.numeric_features
        if all(name in values for name in _FEATURES[:4]):
            state.feature_bins.add(
                tuple(
                    int(np.clip(round(float(values[name]) / 4.0), -8, 8))
                    for name in _FEATURES[:4]
                )
            )
        state.context_sketch.add(
            build_context_graph(snapshot, session_id).context_id
        )
    sequence, frequencies, durations, transitions = regime_stats
    state.regime_sequences.add(_sequence_hash(sequence))
    session_material = repr(
        tuple((event.bid, event.ask, event.last, event.volume) for event in events)
    )
    session_hash = hashlib.sha256(session_material.encode()).hexdigest()
    if session_hash in state.session_hashes:
        state.exact_duplicates += 1
    state.session_hashes.add(session_hash)
    signature = _profile_signature(profile, frequencies, reference_features)
    for previous in state.session_signatures:
        similarity = _signature_similarity(signature, previous)
        state.similarity.add(similarity)
        if similarity >= 0.995:
            state.near_duplicates += 1
    if len(state.session_signatures) < 256:
        state.session_signatures.append(signature)
    for window in _event_window_signatures(events, source_calibration):
        state.source_subsequence_total += 1
        if window in source_signatures:
            state.source_subsequence_hits += 1
    for regime in SYNTHETIC_REGIMES:
        state.regime_frequencies[regime].add(frequencies[regime])
        duration = durations[regime]["mean"]
        if duration is not None:
            state.regime_durations[regime].add(float(duration))
        for target in SYNTHETIC_REGIMES:
            state.transitions[regime][target].add(transitions[regime][target])
    state.block_selections.update(selection_trace)


def _merge_state(target: _StudyState, source: _StudyState) -> None:
    """Merge one independently processed session into the ordered study state."""
    target.sessions += source.sessions
    target.ticks += source.ticks
    target.feature_ready += source.feature_ready
    for side in ("LONG", "SHORT"):
        target.supervised[side] += source.supervised[side]
        target.outcome_times[side].merge(source.outcome_times[side].result())
        for outcome in target.labels[side]:
            target.labels[side][outcome] += source.labels[side][outcome]
    for name in target.metrics:
        target.metrics[name].merge(source.metrics[name].result())
    for name in target.feature_moments:
        target.feature_moments[name].merge(source.feature_moments[name].result())
    target.context_sketch.merge(source.context_sketch)
    target.feature_bins.update(source.feature_bins)
    target.regime_sequences.update(source.regime_sequences)
    target.source_subsequence_hits += source.source_subsequence_hits
    target.source_subsequence_total += source.source_subsequence_total
    for session_hash in source.session_hashes:
        if session_hash in target.session_hashes:
            target.exact_duplicates += 1
        target.session_hashes.add(session_hash)
    for signature in source.session_signatures:
        for previous in target.session_signatures:
            similarity = _signature_similarity(signature, previous)
            target.similarity.add(similarity)
            if similarity >= 0.995:
                target.near_duplicates += 1
        if len(target.session_signatures) < 256:
            target.session_signatures.append(signature)
    for regime in SYNTHETIC_REGIMES:
        target.regime_frequencies[regime].merge(source.regime_frequencies[regime].result())
        target.regime_durations[regime].merge(source.regime_durations[regime].result())
        for other in SYNTHETIC_REGIMES:
            target.transitions[regime][other].merge(
                source.transitions[regime][other].result()
            )
    target.block_selections.update(source.block_selections)


def _initialize_scale_worker(
    real_session: str,
    source_signatures: set[tuple[tuple[float, ...], ...]],
    reference_features: dict[str, tuple[float | None, float | None]],
) -> None:
    global _WORKER_CALIBRATION, _WORKER_SOURCE_SIGNATURES, _WORKER_REFERENCE_FEATURES
    _WORKER_CALIBRATION = calibrate_session(real_session)
    _WORKER_SOURCE_SIGNATURES = source_signatures
    _WORKER_REFERENCE_FEATURES = reference_features


def _analyze_scale_worker(task: tuple[str, str, tuple[tuple[str, int], ...]]) -> _StudyState:
    if (
        _WORKER_CALIBRATION is None
        or _WORKER_SOURCE_SIGNATURES is None
        or _WORKER_REFERENCE_FEATURES is None
    ):
        raise RuntimeError("scale worker was not initialized")
    path, session_id, selection_trace = task
    profile, labeled = _lightweight_profile(path)
    local = _StudyState()
    _consume(
        local,
        profile,
        labeled.snapshots,
        session_id,
        labeled.events,
        _event_regime_stats(labeled.events),
        _WORKER_CALIBRATION,
        _WORKER_SOURCE_SIGNATURES,
        selection_trace,
        _WORKER_REFERENCE_FEATURES,
    )
    return local


def _relative_delta(real: float | None, generated: float | None) -> float | None:
    if real is None or generated is None:
        return None
    return abs(generated - real) / max(abs(real), 1e-12)


def _feature_fidelity(
    state: _StudyState, real_profile: dict[str, object]
) -> dict[str, dict[str, float | None]]:
    result = {}
    for name in _FEATURES:
        real = real_profile["feature_distributions"][name]
        generated = state.feature_moments[name].result()
        real_mean = real["mean"]
        real_std = real["std"]
        generated_mean = generated["mean"]
        generated_std = generated["std"]
        result[name] = {
            "standardized_mean_delta": (
                abs(generated_mean - real_mean) / max(abs(real_std), 1e-12)
                if generated_mean is not None and real_mean is not None and real_std is not None
                else None
            ),
            "std_relative_delta": _relative_delta(real_std, generated_std),
        }
    return result


def _summary(
    state: _StudyState,
    real_profile: dict[str, object],
    real_calibration: SyntheticCalibration,
    previous: dict[str, object] | None,
) -> dict[str, object]:
    metric_map = {
        "reversal_ratio": ("price_dynamics", "reversal_ratio"),
        "return_autocorrelation_lag1": (
            "price_dynamics",
            "return_autocorrelation_lag1",
        ),
        "volatility_clustering_abs_return_lag1": (
            "price_dynamics",
            "volatility_clustering_abs_return_lag1",
        ),
        "robust_return_autocorrelation_lag1": (
            "price_dynamics",
            "robust_return_autocorrelation_lag1",
        ),
        "robust_volatility_clustering": (
            "price_dynamics",
            "robust_volatility_clustering_abs_return_lag1",
        ),
        "tick_interval_mean": ("raw", "tick_intervals_seconds"),
        "spread_mean": ("raw", "spread"),
        "volume_mean": ("raw", "volume"),
        "realized_volatility_mean": (
            "price_dynamics",
            "realized_volatility_log_return",
        ),
    }
    fidelity = {}
    for name, (section, metric) in metric_map.items():
        source = real_profile[section][metric]
        value = source if isinstance(source, (int, float)) else source["mean"]
        state_name = (
            "robust_volatility_clustering_abs_return_lag1"
            if name == "robust_volatility_clustering"
            else name
        )
        generated = state.metrics[state_name].mean if state.metrics[state_name].count else None
        fidelity[name] = {
            "real": float(value) if value is not None else None,
            "synthetic": generated,
            "relative_delta": _relative_delta(value, generated),
        }
    feature_fidelity = _feature_fidelity(state, real_profile)
    label_balance = {}
    for side in ("LONG", "SHORT"):
        counts = state.labels[side]
        label_balance[side] = {
            "TP": counts["TP"],
            "SL": counts["SL"],
            "tp_sl_ratio": counts["TP"] / counts["SL"] if counts["SL"] else None,
        }
    real_labels = real_profile["label_counts"]
    for side in ("LONG", "SHORT"):
        real_ratio = (
            real_labels[side]["TP"] / real_labels[side]["SL"]
            if real_labels[side]["SL"]
            else None
        )
        fidelity[f"{side.lower()}_tp_sl_ratio"] = {
            "real": real_ratio,
            "synthetic": label_balance[side]["tp_sl_ratio"],
            "relative_delta": _relative_delta(
                real_ratio, label_balance[side]["tp_sl_ratio"]
            ),
        }
    real_regimes = real_calibration.regime_frequencies
    synthetic_regimes = {
        regime: state.regime_frequencies[regime].mean
        for regime in SYNTHETIC_REGIMES
    }
    real_durations = real_calibration.regime_durations
    regime_fidelity = {
        "frequencies": {
            regime: {
                "real": real_regimes[regime] if real_regimes else None,
                "synthetic": synthetic_regimes[regime],
                "absolute_delta": (
                    abs(synthetic_regimes[regime] - real_regimes[regime])
                    if real_regimes
                    else None
                ),
            }
            for regime in SYNTHETIC_REGIMES
        },
        "durations_mean": {
            regime: {
                "real": real_durations[regime]["mean"],
                "synthetic": state.regime_durations[regime].mean
                if state.regime_durations[regime].count
                else None,
                "relative_delta": _relative_delta(
                    real_durations[regime]["mean"],
                    state.regime_durations[regime].mean
                    if state.regime_durations[regime].count
                    else None,
                ),
            }
            for regime in SYNTHETIC_REGIMES
        },
        "transitions": {
            source: {
                target: {
                    "real": real_calibration.transitions[source][target],
                    "synthetic": state.transitions[source][target].mean
                    if state.transitions[source][target].count
                    else None,
                    "absolute_delta": (
                        abs(
                            state.transitions[source][target].mean
                            - real_calibration.transitions[source][target]
                        )
                        if state.transitions[source][target].count
                        else None
                    ),
                }
                for target in SYNTHETIC_REGIMES
            }
            for source in SYNTHETIC_REGIMES
        },
    }
    context_count = state.context_sketch.estimate()
    patterns = len(state.regime_sequences)
    feature_coverage = len(state.feature_bins)
    previous_contexts = (
        float(previous["diversity"]["unique_context_estimate"])
        if previous
        else context_count
    )
    previous_patterns = (
        int(previous["diversity"]["regime_sequence_count"])
        if previous
        else patterns
    )
    previous_coverage = (
        int(previous["diversity"]["feature_space_bin_count"])
        if previous
        else feature_coverage
    )
    time_to_outcome = {}
    for side in ("LONG", "SHORT"):
        real_stats = real_profile["time_to_outcome_seconds"][side]
        synthetic_stats = state.outcome_times[side].result()
        time_to_outcome[side] = {
            "real": real_stats,
            "synthetic": synthetic_stats,
            "mean_relative_delta": _relative_delta(
                real_stats["mean"], synthetic_stats["mean"]
            ),
            "std_relative_delta": _relative_delta(
                real_stats["std"], synthetic_stats["std"]
            ),
        }
    block_counts = dict(state.block_selections)
    selection_count = sum(block_counts.values())
    top_blocks = sorted(
        (
            {"regime": regime, "block_index": index, "selections": count}
            for (regime, index), count in block_counts.items()
        ),
        key=lambda item: (-item["selections"], item["regime"], item["block_index"]),
    )
    source_block_reuse = {
        "available_source_blocks": sum(
            len(blocks) for blocks in real_calibration.temporal_blocks_by_regime.values()
        ),
        "effective_unique_blocks": len(block_counts),
        "selection_count": selection_count,
        "reuse_distribution": _stat(block_counts.values()),
        "most_reused_blocks": top_blocks[:10],
        "top_10_selection_share": (
            sum(item["selections"] for item in top_blocks[:10]) / selection_count
            if selection_count
            else 0.0
        ),
    }
    return {
        "coverage": {
            "synthetic_sessions": state.sessions,
            "total_ticks": state.ticks,
            "feature_ready_snapshots": state.feature_ready,
            "long_supervised_examples": state.supervised["LONG"],
            "short_supervised_examples": state.supervised["SHORT"],
            "labels": state.labels,
            "tp_sl_balance": label_balance,
        },
        "fidelity": {
            "metrics": fidelity,
            "feature_distribution": feature_fidelity,
            "regimes": regime_fidelity,
            "time_to_outcome": time_to_outcome,
        },
        "diversity": {
            "unique_context_estimate": context_count,
            "regime_sequence_count": patterns,
            "feature_space_bin_count": feature_coverage,
            "feature_space_dispersion": {
                name: state.feature_moments[name].result() for name in _FEATURES
            },
            "exact_duplicate_session_rate": state.exact_duplicates / state.sessions,
            "near_duplicate_session_rate": state.near_duplicates
            / max(1, state.similarity.count),
            "exact_subsequence_reuse_rate": state.source_subsequence_hits
            / max(1, state.source_subsequence_total),
            "cross_session_similarity": state.similarity.result(),
            "source_block_reuse": source_block_reuse,
        },
        "saturation": {
            "marginal_new_context_rate": max(0.0, context_count - previous_contexts)
            / max(1.0, context_count),
            "marginal_regime_sequence_rate": (patterns - previous_patterns)
            / max(1, patterns),
            "marginal_feature_space_coverage_rate": max(0, feature_coverage - previous_coverage)
            / max(1, feature_coverage),
        },
    }


def _parse_scales(scales: Iterable[int]) -> tuple[int, ...]:
    result = tuple(sorted(set(int(value) for value in scales)))
    if not result or any(value <= 0 or value > 5000 for value in result):
        raise ValueError("scales must be positive and no greater than 5000")
    return result


def _fidelity_is_acceptable(report: dict[str, object]) -> bool:
    fidelity = report["fidelity"]
    metrics = fidelity["metrics"]
    if any(
        value["relative_delta"] is not None and value["relative_delta"] > 1.0
        for value in metrics.values()
    ):
        return False
    for value in fidelity["feature_distribution"].values():
        if any(
            value[name] is not None and value[name] > 1.0
            for name in ("standardized_mean_delta", "std_relative_delta")
        ):
            return False
    for value in fidelity["regimes"]["frequencies"].values():
        if value["absolute_delta"] is not None and value["absolute_delta"] > 0.10:
            return False
    for value in fidelity["regimes"]["durations_mean"].values():
        if value["relative_delta"] is not None and value["relative_delta"] > 1.0:
            return False
    for source in fidelity["regimes"]["transitions"].values():
        for value in source.values():
            if value["absolute_delta"] is not None and value["absolute_delta"] > 0.50:
                return False
    for value in fidelity["time_to_outcome"].values():
        if any(
            value[name] is not None and value[name] > 1.0
            for name in ("mean_relative_delta", "std_relative_delta")
        ):
            return False
    return True


def _readiness_eligibility(
    calibration: SyntheticCalibration, real_profile: dict[str, object]
) -> tuple[bool, tuple[str, ...]]:
    blockers = []
    if calibration.symbol != "WINV26":
        blockers.append("real calibration symbol is not WINV26")
    if int(real_profile["tick_count"]) < 1_000_000:
        blockers.append("real calibration is not a full-scale session")
    if int(real_profile["feature_ready_snapshot_count"]) < 1_000_000:
        blockers.append("real calibration lacks full feature-ready coverage")
    return not blockers, tuple(blockers)


def _fidelity_checkpoint_states(
    checkpoint_tasks: dict[int, list[tuple[str, str, tuple[tuple[str, int], ...]]]],
    *,
    real_session: str | Path,
    source_signatures: set[tuple[tuple[float, ...], ...]],
    reference_features: dict[str, tuple[float | None, float | None]],
    workers: int,
) -> dict[int, _StudyState]:
    states = {scale: _StudyState() for scale in checkpoint_tasks}
    all_tasks = [
        (scale, task)
        for scale, tasks in checkpoint_tasks.items()
        for task in tasks
    ]
    if not all_tasks:
        return states
    if workers == 1:
        global _WORKER_CALIBRATION, _WORKER_SOURCE_SIGNATURES, _WORKER_REFERENCE_FEATURES
        _WORKER_CALIBRATION = calibrate_session(real_session)
        _WORKER_SOURCE_SIGNATURES = source_signatures
        _WORKER_REFERENCE_FEATURES = reference_features
        analyzed = (
            (scale, _analyze_scale_worker(task)) for scale, task in all_tasks
        )
        for scale, local in analyzed:
            _merge_state(states[scale], local)
        return states
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_scale_worker,
        initargs=(str(real_session), source_signatures, reference_features),
    ) as executor:
        futures = [
            (scale, executor.submit(_analyze_scale_worker, task))
            for scale, task in all_tasks
        ]
        for scale, future in futures:
            _merge_state(states[scale], future.result())
    return states


def run_scale_study(
    real_session: str | Path,
    *,
    scales: Iterable[int] = DEFAULT_SCALE_POINTS,
    tick_count: int | None = None,
    seed: int = 17,
    max_runtime_seconds: float | None = None,
    workers: int = 1,
) -> dict[str, object]:
    """Run a fast diversity study with bounded production-fidelity checkpoints."""
    scale_points = _parse_scales(scales)
    calibration = calibrate_session(real_session)
    real_profile = profile_session(real_session)
    readiness_eligible, readiness_blockers = _readiness_eligibility(calibration, real_profile)
    if tick_count is None:
        outcome_means = [
            real_profile["time_to_outcome_seconds"][side]["mean"]
            for side in ("LONG", "SHORT")
        ]
        longest_outcome = max((float(value) for value in outcome_means if value), default=20.0)
        target_seconds = max(
            4.0 * longest_outcome,
            2.0 * 2048.0 * calibration.mean_interval_seconds,
        )
        tick_count = int(
            math.ceil(target_seconds / calibration.mean_interval_seconds / 2048.0) * 2048
        )
    if tick_count <= 0 or tick_count > 100_000:
        raise ValueError("study tick count must be between 1 and 100000")
    if max_runtime_seconds is not None and max_runtime_seconds <= 0:
        raise ValueError("max runtime seconds must be positive")
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8")
    source_signatures = _source_window_signatures(calibration)
    reference_features = {
        name: (
            real_profile["feature_distributions"][name]["mean"],
            real_profile["feature_distributions"][name]["std"],
        )
        for name in _FEATURES
    }
    fast_state = _FastState()
    reports: list[dict[str, object]] = []
    maximum = scale_points[-1]
    stopped_early = False
    stop_reason: str | None = None
    tracemalloc.start()
    started = time.perf_counter()
    checkpoint_tasks: dict[int, list[tuple[str, str, tuple[tuple[str, int], ...]]]] = {
        scale: [] for scale in scale_points
    }
    completed_scales: list[int] = []
    fast_summaries: dict[int, dict[str, object]] = {}
    fast_previous: dict[str, object] | None = None
    generated_sessions = 0
    with TemporaryDirectory(prefix="sn1per-scale-study-") as temporary:
        def consume_generated(
            offset: int,
            local: _FastState,
            events: tuple | None,
            selection_trace: tuple[tuple[str, int], ...],
        ) -> None:
            nonlocal fast_previous, generated_sessions
            _merge_fast_state(fast_state, local)
            session_number = offset + 1
            generated_sessions = session_number
            checkpoint_scales = [
                scale
                for scale in scale_points
                if max(0, scale - 25) <= offset < scale
            ]
            if checkpoint_scales and events is not None:
                path = TickRecorder(temporary).record(
                    events,
                    symbol=calibration.symbol,
                    session_id=f"scale-{offset}",
                    origin="SYNTHETIC",
                ).path
                for scale in checkpoint_scales:
                    checkpoint_tasks[scale].append(
                        (str(path), f"scale-{offset}", tuple(selection_trace))
                    )
            if session_number in scale_points:
                completed_scales.append(session_number)
                fast_summaries[session_number] = _fast_summary(
                    fast_state, fast_previous, calibration
                )
                fast_previous = fast_summaries[session_number]

        def task_for(offset: int) -> tuple[int, int, int, bool]:
            retain = any(max(0, scale - 25) <= offset < scale for scale in scale_points)
            return offset, tick_count, seed + offset, retain

        if workers == 1:
            for offset in range(maximum):
                if (
                    max_runtime_seconds is not None
                    and time.perf_counter() - started >= max_runtime_seconds
                ):
                    stopped_early = True
                    stop_reason = "max_runtime_seconds_exceeded"
                    break
                trace_list: list[tuple[str, int]] = []
                events = generate_events(
                    calibration,
                    tick_count=tick_count,
                    seed=seed + offset,
                    selection_trace=trace_list,
                )
                local = _FastState()
                _fast_consume(
                    local, events, calibration, source_signatures, tuple(trace_list)
                )
                consume_generated(offset, local, events, tuple(trace_list))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_initialize_generation_worker,
                initargs=(str(real_session),),
            ) as executor:
                pending = []
                for offset in range(maximum):
                    if (
                        max_runtime_seconds is not None
                        and time.perf_counter() - started >= max_runtime_seconds
                    ):
                        stopped_early = True
                        stop_reason = "max_runtime_seconds_exceeded"
                        break
                    pending.append(executor.submit(_generate_fast_worker, task_for(offset)))
                    if len(pending) >= workers * 2:
                        for future in pending:
                            consume_generated(*future.result())
                        pending = []
                for future in pending:
                    consume_generated(*future.result())
        if completed_scales:
            checkpoint_states = _fidelity_checkpoint_states(
                checkpoint_tasks,
                real_session=real_session,
                source_signatures=source_signatures,
                reference_features=reference_features,
                workers=workers,
            )
            for scale in completed_scales:
                fast = fast_summaries[scale]
                checkpoint = _summary(
                    checkpoint_states[scale], real_profile, calibration, None
                )
                current = dict(checkpoint)
                current["scale"] = scale
                current["ticks_per_session"] = tick_count
                current["coverage"] = dict(checkpoint["coverage"])
                current["coverage"].update(
                    {
                        "synthetic_sessions": fast["sessions"],
                        "total_ticks": fast["ticks"],
                        "fidelity_checkpoint_sessions": checkpoint_states[scale].sessions,
                    }
                )
                current["diversity"] = {
                    "unique_context_estimate": checkpoint["diversity"]["unique_context_estimate"],
                    "regime_sequence_count": fast["regime_sequence_count"],
                    "feature_space_bin_count": fast["feature_proxy_bin_count"],
                    "feature_space_dispersion": fast["path_dispersion"],
                    "path_dispersion_gain": fast["marginal_gain"][
                        "path_dispersion_gain"
                    ],
                    "exact_duplicate_session_rate": fast["exact_duplicate_session_rate"],
                    "near_duplicate_session_rate": fast["near_duplicate_session_rate"],
                    "exact_subsequence_reuse_rate": fast["source_subsequence_reuse_rate"],
                    "cross_session_similarity": fast["cross_session_similarity"],
                    "source_block_reuse": fast["source_block_reuse"],
                    "fast_context_fingerprint_estimate": fast["unique_fingerprint_estimate"],
                    "fidelity_checkpoint": checkpoint["diversity"],
                }
                current["saturation"] = {
                    "marginal_new_context_rate": fast["marginal_gain"]["new_fingerprint_rate"],
                    "marginal_regime_sequence_rate": fast["marginal_gain"]["regime_sequence_rate"],
                    "marginal_feature_space_coverage_rate": fast["marginal_gain"][
                        "feature_proxy_coverage_rate"
                    ],
                }
                current["fast_diversity"] = fast
                current["fidelity_checkpoint"] = {
                    "sessions": checkpoint_states[scale].sessions,
                    "report": checkpoint,
                }
                reports.append(current)
        elif completed_scales:
            stopped_early = True
            stop_reason = stop_reason or "max_runtime_seconds_exceeded_before_fidelity_checkpoint"
        if generated_sessions < maximum and not stopped_early:
            stopped_early = True
            stop_reason = "max_runtime_seconds_exceeded"
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    evaluated_scales = tuple(int(item["scale"]) for item in reports)
    recommended: int | str = "UNDETERMINED"
    saturation_observed = False
    for item in reports[1:]:
        saturation = item["saturation"]
        if all(float(value) <= 0.01 for value in saturation.values()):
            recommended = int(item["scale"])
            saturation_observed = True
            break
    fidelity_ok = all(_fidelity_is_acceptable(item) for item in reports)
    duplicate_ok = all(
        item["diversity"]["near_duplicate_session_rate"] < 0.05 for item in reports
    )
    study_kind = "REAL_SCALE_STUDY" if readiness_eligible else "UNIT_TEST_OR_REDUCED_STUDY"
    return {
        "schema_version": SCALE_STUDY_SCHEMA_VERSION,
        "real_session_id": calibration.source_session_id,
        "calibration_provenance": {
            "real_session_path": str(Path(real_session).resolve()),
            "real_symbol": calibration.symbol,
            "real_ticks_used_for_calibration": real_profile["tick_count"],
            "real_feature_ready_snapshots": real_profile["feature_ready_snapshot_count"],
            "real_mean_interval_seconds": calibration.mean_interval_seconds,
            "real_ticks_per_second": 1.0 / calibration.mean_interval_seconds,
            "session_length_rationale": (
                "Derived from four times the longer real LONG/SHORT mean outcome time "
                "and at least two 2,048-tick blocks, rounded to a block boundary; "
                "this preserves multiple TP50/SL25 outcome opportunities and a "
                "regime transition."
            ),
        },
        "seed": seed,
        "requested_scales": scale_points,
        "scales_evaluated": evaluated_scales,
        "study_ticks_per_session": tick_count,
        "synthetic_session_duration_seconds": tick_count * calibration.mean_interval_seconds,
        "scales": reports,
        "recommended_synthetic_scale": recommended,
        "saturation_observed": saturation_observed,
        "study_kind": study_kind,
        "readiness_eligible": readiness_eligible,
        "readiness_blockers": readiness_blockers,
        "synthetic_scale_ready": bool(
            readiness_eligible and fidelity_ok and duplicate_ok and saturation_observed
        ),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "resource": {
            "wall_clock_seconds": time.perf_counter() - started,
            "peak_tracemalloc_mb": peak / (1024 * 1024),
            "persistent_population_output": False,
            "analysis_path": "FAST_DIVERSITY_WITH_FIDELITY_CHECKPOINTS",
            "fidelity_checkpoint_sessions": sum(
                int(item["fidelity_checkpoint"]["sessions"]) for item in reports
            ),
            "baseline_reference": {
                "analysis_path": "FULL_FIDELITY_EVERY_SESSION",
                "sessions": 500,
                "wall_clock_seconds": 1157.08,
                "sessions_per_second": 500 / 1157.08,
                "ticks_per_second_at_4096": 500 * 4096 / 1157.08,
            },
            "observed_sessions_per_second": fast_state.sessions
            / max(time.perf_counter() - started, 1e-9),
            "observed_ticks_per_second": fast_state.ticks
            / max(time.perf_counter() - started, 1e-9),
        },
        "deterministic_summary": {
            "schema_version": SCALE_STUDY_SCHEMA_VERSION,
            "real_session_id": calibration.source_session_id,
            "seed": seed,
            "requested_scales": scale_points,
            "scales_evaluated": evaluated_scales,
            "study_ticks_per_session": tick_count,
            "synthetic_session_duration_seconds": tick_count * calibration.mean_interval_seconds,
            "scales": reports,
            "recommended_synthetic_scale": recommended,
            "saturation_observed": saturation_observed,
            "study_kind": study_kind,
            "readiness_eligible": readiness_eligible,
            "readiness_blockers": readiness_blockers,
            "synthetic_scale_ready": bool(
                readiness_eligible and fidelity_ok and duplicate_ok and saturation_observed
            ),
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
        },
    }
