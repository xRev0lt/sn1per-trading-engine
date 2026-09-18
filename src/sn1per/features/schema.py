"""Versioned causal feature schemas and their V2 ownership register."""

from dataclasses import dataclass

from ..domain.intelligence_v2 import (
    V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
    V1_DIRECTIONAL_FEATURE_NAMES,
    V1_FEATURE_OWNERSHIP,
    V1_SHARED_FEATURE_NAMES,
    FeatureOwnership,
    feature_names_for_owner,
)

FEATURE_SCHEMA_VERSION = "features-v0"

FEATURE_NAMES = (
    "return_1",
    "return_5",
    "momentum_5",
    "price_velocity_1",
    "distance_to_recent_high_10",
    "distance_to_recent_low_10",
    "session_vwap",
    "price_to_vwap",
    "vwap_slope_5",
    "ema_9",
    "ema_20",
    "ema_50",
    "ema_9_distance",
    "ema_20_distance",
    "ema_50_distance",
    "ema_9_20_spread",
    "ema_20_50_spread",
    "ema_9_slope",
    "ema_20_slope",
    "ema_50_slope",
    "volume_current",
    "volume_relative_20",
    "volume_acceleration_1",
    "spread",
    "tick_rate_10",
    "tick_velocity_10",
    "up_down_balance_10",
    "tick_imbalance_10",
    "realized_volatility_10",
    "recent_range_10",
)


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    version: str
    names: tuple[str, ...]
    warmup_windows: tuple[int, ...]


V0_FEATURE_SCHEMA = FeatureSchema(
    version=FEATURE_SCHEMA_VERSION,
    names=FEATURE_NAMES,
    warmup_windows=(1, 2, 5, 9, 10, 20, 50),
)

V1_FEATURE_SCHEMA_VERSION = "features-v1"

V1_FEATURE_NAMES = (
    "return_1",
    "return_5",
    "momentum_5_norm",
    "price_velocity_1_norm",
    "distance_to_recent_high_10_norm",
    "distance_to_recent_low_10_norm",
    "price_to_ema_9_norm",
    "price_to_ema_20_norm",
    "price_to_ema_50_norm",
    "ema_9_20_spread_norm",
    "ema_20_50_spread_norm",
    "ema_9_slope_norm",
    "ema_20_slope_norm",
    "ema_50_slope_norm",
    "ema_ordering",
    "trend_persistence_10",
    "price_to_vwap_norm",
    "vwap_slope_norm",
    "body_size_norm",
    "candle_range_norm",
    "upper_wick_norm",
    "lower_wick_norm",
    "body_range_ratio",
    "close_position_in_range",
    "candle_direction",
    "range_expansion",
    "consecutive_direction",
    "hh_hl_lh_ll",
    "breakout_rejection",
    "pullback_depth_norm",
    "candle_range_vs_volatility",
    "candle_sequence_direction",
    "candle_sequence_consistency",
    "volume_relative_20",
    "volume_acceleration_1_norm",
    "spread_norm",
    "tick_rate_10",
    "tick_velocity_10",
    "up_down_balance_10",
    "tick_imbalance_10",
    "realized_volatility_10",
    "volatility_regime",
    "trend_strength",
    "compression_expansion",
    "minutes_since_session_open",
    "minutes_to_session_close",
    "normalized_session_progress",
    "session_progress_sin",
    "session_progress_cos",
    "relative_tick_rate_by_time",
    "relative_volume_by_time",
    "relative_volatility_by_time",
    "relative_range_by_time",
    "relative_spread_by_time",
    "liquidity_activity_regime",
)

V1_FEATURE_SCHEMA = FeatureSchema(
    version=V1_FEATURE_SCHEMA_VERSION,
    names=V1_FEATURE_NAMES,
    warmup_windows=(1, 2, 5, 9, 10, 20, 50),
)

# Public aliases keep ownership next to the versioned feature schema while
# retaining one canonical mapping in the V2 domain contracts.
FEATURE_OWNERSHIP = V1_FEATURE_OWNERSHIP
DIRECTIONAL_FEATURE_NAMES = V1_DIRECTIONAL_FEATURE_NAMES
CONFIDENCE_CONTEXT_FEATURE_NAMES = V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
SHARED_FEATURE_NAMES = V1_SHARED_FEATURE_NAMES

if set(V1_FEATURE_NAMES) != set(FEATURE_OWNERSHIP):
    raise RuntimeError("every features-v1 feature must have exactly one V2 owner")


def feature_owner(name: str) -> FeatureOwnership:
    """Return the explicit V2 owner for a features-v1 name."""
    try:
        return FEATURE_OWNERSHIP[name]
    except KeyError as exc:
        raise KeyError(f"unknown features-v1 feature: {name}") from exc


def feature_names(owner: FeatureOwnership) -> tuple[str, ...]:
    """Return owner names in deterministic order."""
    return feature_names_for_owner(owner)


def feature_views_from_snapshot(snapshot, prediction_id: str | None = None):
    """Partition one features-v1 snapshot into the two V2 runtime views."""
    from ..domain.intelligence_v2 import feature_views_from_snapshot as partition

    return partition(snapshot, prediction_id)


def feature_schema(version: str) -> FeatureSchema:
    """Resolve a supported schema without coupling callers to a global version."""
    if version == V0_FEATURE_SCHEMA.version:
        return V0_FEATURE_SCHEMA
    if version == V1_FEATURE_SCHEMA.version:
        return V1_FEATURE_SCHEMA
    raise ValueError(f"unsupported feature schema: {version}")
