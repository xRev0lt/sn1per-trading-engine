"""Deterministic, causal, incremental V0 and V1 feature engine."""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timezone
from typing import Deque

from ..domain import FeatureSnapshot, MarketEvent
from .context import SessionContext, TimeBaseline
from .schema import (
    FEATURE_SCHEMA_VERSION,
    V1_FEATURE_SCHEMA_VERSION,
)


class FeatureEngineError(ValueError):
    """Raised when an event cannot be processed causally."""


def _finite(value: float | int | None) -> bool:
    return value is not None and math.isfinite(float(value))


def _mean(values: Deque[float]) -> float:
    return sum(values) / len(values)


class FeatureEngine:
    """Compute features using only the current event and bounded prior state."""

    def __init__(
        self,
        schema_version: str = FEATURE_SCHEMA_VERSION,
        *,
        session_context: SessionContext | None = None,
        time_baseline: TimeBaseline | None = None,
        session_id: str | None = None,
    ) -> None:
        if schema_version not in (FEATURE_SCHEMA_VERSION, V1_FEATURE_SCHEMA_VERSION):
            raise FeatureEngineError(f"unsupported feature schema: {schema_version}")
        self.schema_version = schema_version
        self.session_context = session_context
        self.time_baseline = time_baseline
        if time_baseline is not None and session_id is not None:
            time_baseline.begin_session(session_id)
        self._prices: Deque[tuple[datetime, float]] = deque(maxlen=50)
        self._returns: Deque[float] = deque(maxlen=10)
        self._vwap_history: Deque[tuple[datetime, float]] = deque(maxlen=5)
        self._volumes: Deque[float] = deque(maxlen=20)
        self._ticks: Deque[tuple[datetime, float, int]] = deque(maxlen=10)
        self._emas: dict[int, float | None] = {9: None, 20: None, 50: None}
        self._ema_history: dict[int, Deque[tuple[datetime, float]]] = {
            period: deque(maxlen=2) for period in self._emas
        }
        self._session_price_volume = 0.0
        self._session_volume = 0.0
        self._range_history: Deque[float] = deque(maxlen=20)
        self._last_timestamp: datetime | None = None

    @property
    def rolling_state_lengths(self) -> dict[str, int]:
        """Expose bounded state sizes for diagnostics and invariant tests."""
        return {
            "prices": len(self._prices),
            "returns": len(self._returns),
            "vwap_history": len(self._vwap_history),
            "volumes": len(self._volumes),
            "ticks": len(self._ticks),
        }

    def update(self, event: MarketEvent) -> FeatureSnapshot:
        timestamp = self._utc_timestamp(event.timestamp_utc)
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise FeatureEngineError("market events must be chronological")
        self._last_timestamp = timestamp

        quality_flags: set[str] = set()
        quality_flags.update(event.session_quality_flags)
        features: dict[str, float] = {}
        price = self._price(event)
        if price is None:
            quality_flags.add("missing:price")
        else:
            self._update_price_features(timestamp, price, features, quality_flags)
            self._update_vwap(timestamp, price, event.volume, features, quality_flags)
            self._update_ema(timestamp, price, features, quality_flags)
            self._update_microstructure(timestamp, price, features, quality_flags)
            self._update_volatility(features, quality_flags)
        self._update_volume(event.volume, features, quality_flags)
        self._update_spread(event, features, quality_flags)

        context = {}
        if event.symbol_context:
            context["symbol"] = event.symbol_context
        if self.schema_version == V1_FEATURE_SCHEMA_VERSION and price is not None:
            numeric_features, regime = self._v1_features(
                timestamp, price, features, quality_flags
            )
            context["liquidity_activity_regime"] = regime
        elif self.schema_version == V1_FEATURE_SCHEMA_VERSION:
            numeric_features = {}
        else:
            numeric_features = features
        return FeatureSnapshot(
            timestamp_utc=timestamp,
            feature_schema_version=self.schema_version,
            numeric_features={
                name: value for name, value in numeric_features.items() if math.isfinite(value)
            },
            context_features=context,
            quality_flags=frozenset(sorted(quality_flags)),
        )

    def finish_session(self) -> None:
        """Commit current-session baseline samples after the session ends."""
        if self.time_baseline is not None:
            self.time_baseline.finish_session()

    @staticmethod
    def _utc_timestamp(timestamp: datetime) -> datetime:
        if timestamp.tzinfo is None:
            raise FeatureEngineError("market event timestamps must be timezone-aware")
        return timestamp.astimezone(timezone.utc)

    @staticmethod
    def _price(event: MarketEvent) -> float | None:
        if _finite(event.last) and float(event.last) > 0:
            return float(event.last)
        if _finite(event.bid) and _finite(event.ask) and event.bid > 0 and event.ask > 0:
            return (float(event.bid) + float(event.ask)) / 2
        for candidate in (event.bid, event.ask):
            if _finite(candidate) and float(candidate) > 0:
                return float(candidate)
        return None

    def _update_price_features(
        self,
        timestamp: datetime,
        price: float,
        features: dict[str, float],
        quality_flags: set[str],
    ) -> None:
        if self._prices:
            previous_timestamp, previous_price = self._prices[-1]
            elapsed = (timestamp - previous_timestamp).total_seconds()
            if previous_price > 0:
                features["return_1"] = price / previous_price - 1
                if price > 0:
                    self._returns.append(math.log(price / previous_price))
                if elapsed > 0:
                    features["price_velocity_1"] = (price - previous_price) / elapsed
                else:
                    quality_flags.add("missing:elapsed_time")
        else:
            quality_flags.add("warmup:return_1")

        if len(self._prices) >= 5:
            old_timestamp, old_price = self._prices[-5]
            if old_price > 0:
                features["return_5"] = price / old_price - 1
                features["momentum_5"] = price - old_price
                if (timestamp - old_timestamp).total_seconds() <= 0:
                    quality_flags.add("missing:elapsed_time")
        else:
            quality_flags.add("warmup:return_5")

        prices = [old_price for _, old_price in self._prices]
        prices.append(price)
        if len(prices) >= 10:
            features["distance_to_recent_high_10"] = price - max(prices[-10:])
            features["distance_to_recent_low_10"] = price - min(prices[-10:])
        else:
            quality_flags.add("warmup:recent_range_10")
        self._prices.append((timestamp, price))

    def _v1_features(
        self,
        timestamp: datetime,
        price: float,
        base: dict[str, float],
        quality_flags: set[str],
    ) -> tuple[dict[str, float], str]:
        """Return stationary, causal features derived from the bounded V0 state."""
        ema9 = base.get("ema_9")
        ema20 = base.get("ema_20")
        ema50 = base.get("ema_50")
        vwap = base.get("session_vwap")
        recent_range = max(base.get("recent_range_10", 0.0), base.get("spread", 0.0), 1e-9)
        volatility = base.get("realized_volatility_10", 0.0)
        self._range_history.append(recent_range)
        prior_ranges = list(self._range_history)[:-1]
        reference_range = (
            sorted(prior_ranges)[len(prior_ranges) // 2] if prior_ranges else recent_range
        ) or recent_range
        prices = [value for _, value in self._prices]
        candle = prices[-5:] if len(prices) >= 5 else prices
        previous_candle = prices[-10:-5] if len(prices) >= 10 else []
        open_price = candle[0] if candle else price
        close_price = candle[-1] if candle else price
        high = max(candle) if candle else price
        low = min(candle) if candle else price
        candle_range = max(high - low, 1e-9)
        body = close_price - open_price
        upper_wick = high - max(open_price, close_price)
        lower_wick = min(open_price, close_price) - low
        directions = [
            1 if b > a else -1 if b < a else 0
            for a, b in zip(prices[-10:-1], prices[-9:])
        ]
        nonzero = [direction for direction in directions if direction]
        latest_direction = nonzero[-1] if nonzero else 0
        consecutive = 0
        for direction in reversed(nonzero):
            if direction != latest_direction:
                break
            consecutive += 1
        sequence_direction = sum(nonzero) / len(nonzero) if nonzero else 0.0
        previous_high = max(previous_candle) if previous_candle else high
        previous_low = min(previous_candle) if previous_candle else low
        hh_hl_lh_ll = (
            1.0 if high > previous_high and low > previous_low
            else -1.0 if high < previous_high and low < previous_low
            else 0.0
        )
        breakout_rejection = (
            1.0 if high > previous_high and close_price < previous_high
            else -1.0 if low < previous_low and close_price > previous_low
            else 0.0
        )
        ema_ordering = (
            1.0 if ema9 is not None and ema20 is not None and ema50 is not None
            and ema9 > ema20 > ema50
            else -1.0 if ema9 is not None and ema20 is not None and ema50 is not None
            and ema9 < ema20 < ema50
            else 0.0
        )
        trend_strength = sum(
            (
                ema_ordering,
                1.0 if base.get("ema_9_20_spread", 0.0) > 0
                else -1.0 if base.get("ema_9_20_spread", 0.0) < 0 else 0.0,
                1.0 if base.get("ema_20_50_spread", 0.0) > 0
                else -1.0 if base.get("ema_20_50_spread", 0.0) < 0 else 0.0,
                1.0 if base.get("momentum_5", 0.0) > 0
                else -1.0 if base.get("momentum_5", 0.0) < 0 else 0.0,
            )
        ) / 4.0
        volatility_ratio = volatility / max(reference_range / max(len(candle), 1), 1e-9)
        range_expansion = candle_range / max(reference_range, 1e-9)
        time_features, regime = self._time_features(timestamp, base, quality_flags)
        return {
            "return_1": base.get("return_1", 0.0),
            "return_5": base.get("return_5", 0.0),
            "momentum_5_norm": base.get("momentum_5", 0.0) / recent_range,
            "price_velocity_1_norm": base.get("price_velocity_1", 0.0) / recent_range,
            "distance_to_recent_high_10_norm": (
                base.get("distance_to_recent_high_10", 0.0) / recent_range
            ),
            "distance_to_recent_low_10_norm": (
                base.get("distance_to_recent_low_10", 0.0) / recent_range
            ),
            "price_to_ema_9_norm": (price - ema9) / recent_range if ema9 is not None else 0.0,
            "price_to_ema_20_norm": (price - ema20) / recent_range if ema20 is not None else 0.0,
            "price_to_ema_50_norm": (price - ema50) / recent_range if ema50 is not None else 0.0,
            "ema_9_20_spread_norm": base.get("ema_9_20_spread", 0.0) / recent_range,
            "ema_20_50_spread_norm": base.get("ema_20_50_spread", 0.0) / recent_range,
            "ema_9_slope_norm": base.get("ema_9_slope", 0.0) / recent_range,
            "ema_20_slope_norm": base.get("ema_20_slope", 0.0) / recent_range,
            "ema_50_slope_norm": base.get("ema_50_slope", 0.0) / recent_range,
            "ema_ordering": ema_ordering,
            "trend_persistence_10": sequence_direction,
            "price_to_vwap_norm": (price - vwap) / recent_range if vwap is not None else 0.0,
            "vwap_slope_norm": base.get("vwap_slope_5", 0.0) / recent_range,
            "body_size_norm": body / recent_range,
            "candle_range_norm": candle_range / recent_range,
            "upper_wick_norm": upper_wick / recent_range,
            "lower_wick_norm": lower_wick / recent_range,
            "body_range_ratio": body / candle_range,
            "close_position_in_range": (close_price - low) / candle_range,
            "candle_direction": 1.0 if body > 0 else -1.0 if body < 0 else 0.0,
            "range_expansion": candle_range / max(reference_range, 1e-9),
            "consecutive_direction": float(latest_direction * consecutive),
            "hh_hl_lh_ll": hh_hl_lh_ll,
            "breakout_rejection": breakout_rejection,
            "pullback_depth_norm": min(1.0, abs(body) / recent_range),
            "candle_range_vs_volatility": volatility_ratio,
            "candle_sequence_direction": sequence_direction,
            "candle_sequence_consistency": abs(sequence_direction),
            "volume_relative_20": base.get("volume_relative_20", 0.0),
            "volume_acceleration_1_norm": base.get("volume_acceleration_1", 0.0)
            / max(base.get("volume_current", 0.0), 1e-9),
            "spread_norm": base.get("spread", 0.0) / recent_range,
            "tick_rate_10": base.get("tick_rate_10", 0.0),
            "tick_velocity_10": base.get("tick_velocity_10", 0.0),
            "up_down_balance_10": base.get("up_down_balance_10", 0.0),
            "tick_imbalance_10": base.get("tick_imbalance_10", 0.0),
            "realized_volatility_10": volatility,
            "volatility_regime": (
                1.0 if volatility_ratio > 1.5
                else -1.0 if volatility_ratio < 0.75 else 0.0
            ),
            "trend_strength": trend_strength,
            "compression_expansion": (
                range_expansion if range_expansion >= 1 else -range_expansion
            ),
            **time_features,
        }, regime

    def _time_features(
        self,
        timestamp: datetime,
        base: dict[str, float],
        quality_flags: set[str],
    ) -> tuple[dict[str, float], str]:
        if self.session_context is None:
            quality_flags.add("missing:session_context")
            time_values = {
                "minutes_since_session_open": 0.0,
                "minutes_to_session_close": 0.0,
                "normalized_session_progress": 0.0,
                "session_progress_sin": 0.0,
                "session_progress_cos": 1.0,
            }
        else:
            since_open, to_close, progress = self.session_context.progress(timestamp)
            angle = 2 * math.pi * progress
            time_values = {
                "minutes_since_session_open": since_open,
                "minutes_to_session_close": to_close,
                "normalized_session_progress": progress,
                "session_progress_sin": math.sin(angle),
                "session_progress_cos": math.cos(angle),
            }

        raw = {
            "tick_rate": base.get("tick_rate_10"),
            "volume": base.get("volume_current"),
            "volatility": base.get("realized_volatility_10"),
            "range": base.get("recent_range_10"),
            "spread": base.get("spread"),
        }
        ratios: dict[str, float] = {}
        for metric, value in raw.items():
            if value is None or not math.isfinite(value) or value < 0:
                quality_flags.add(f"missing:relative_{metric}_by_time")
                ratios[metric] = 1.0
            elif self.time_baseline is None:
                quality_flags.add("missing:time_baseline")
                ratios[metric] = 1.0
            else:
                ratios[metric] = self.time_baseline.ratio(
                    timestamp,
                    metric,
                    value,
                    session_context=self.session_context,
                )
        if self.time_baseline is not None and self.time_baseline.session_active:
            self.time_baseline.observe(
                timestamp,
                {metric: value for metric, value in raw.items() if value is not None},
                session_context=self.session_context,
            )

        activity_values = [
            ratios["tick_rate"],
            ratios["volume"],
            ratios["volatility"],
            ratios["range"],
            1 / max(ratios["spread"], 1e-9),
        ]
        activity_score = sum(activity_values) / len(activity_values)
        regime = (
            "QUIET" if activity_score < 0.67
            else "NORMAL" if activity_score < 1.33
            else "ACTIVE" if activity_score < 2.0
            else "EXTREME"
        )
        regime_code = {"QUIET": 0.0, "NORMAL": 1.0, "ACTIVE": 2.0, "EXTREME": 3.0}[regime]
        return {
            **time_values,
            "relative_tick_rate_by_time": ratios["tick_rate"],
            "relative_volume_by_time": ratios["volume"],
            "relative_volatility_by_time": ratios["volatility"],
            "relative_range_by_time": ratios["range"],
            "relative_spread_by_time": ratios["spread"],
            "liquidity_activity_regime": regime_code,
        }, regime

    def _update_vwap(
        self,
        timestamp: datetime,
        price: float,
        volume: float,
        features: dict[str, float],
        quality_flags: set[str],
    ) -> None:
        if _finite(volume) and float(volume) >= 0:
            self._session_price_volume += price * float(volume)
            self._session_volume += float(volume)
        if self._session_volume <= 0:
            quality_flags.add("missing:positive_volume_for_vwap")
            return
        vwap = self._session_price_volume / self._session_volume
        features["session_vwap"] = vwap
        features["price_to_vwap"] = price - vwap
        if self._vwap_history:
            old_timestamp, old_vwap = self._vwap_history[0]
            elapsed = (timestamp - old_timestamp).total_seconds()
            if len(self._vwap_history) >= 5 and elapsed > 0:
                features["vwap_slope_5"] = (vwap - old_vwap) / elapsed
            elif len(self._vwap_history) < 5:
                quality_flags.add("warmup:vwap_slope_5")
        else:
            quality_flags.add("warmup:vwap_slope_5")
        self._vwap_history.append((timestamp, vwap))

    def _update_ema(
        self,
        timestamp: datetime,
        price: float,
        features: dict[str, float],
        quality_flags: set[str],
    ) -> None:
        price_count = len(self._prices)
        for period, previous_ema in self._emas.items():
            if price_count < period:
                quality_flags.add(f"warmup:ema_{period}")
                continue
            if previous_ema is None:
                recent_prices = [value for _, value in self._prices]
                ema = sum(recent_prices[-period:]) / period
            else:
                alpha = 2 / (period + 1)
                ema = alpha * price + (1 - alpha) * previous_ema
            self._emas[period] = ema
            self._ema_history[period].append((timestamp, ema))
            features[f"ema_{period}"] = ema
            features[f"ema_{period}_distance"] = price - ema
            if len(self._ema_history[period]) < 2:
                quality_flags.add(f"warmup:ema_{period}_slope")
            else:
                old_timestamp, old_ema = self._ema_history[period][0]
                elapsed = (timestamp - old_timestamp).total_seconds()
                if elapsed > 0:
                    features[f"ema_{period}_slope"] = (ema - old_ema) / elapsed
        if self._emas[9] is not None and self._emas[20] is not None:
            features["ema_9_20_spread"] = self._emas[9] - self._emas[20]
        if self._emas[20] is not None and self._emas[50] is not None:
            features["ema_20_50_spread"] = self._emas[20] - self._emas[50]

    def _update_volume(
        self, volume: float, features: dict[str, float], quality_flags: set[str]
    ) -> None:
        if not _finite(volume) or float(volume) < 0:
            quality_flags.add("missing:volume")
            return
        current = float(volume)
        features["volume_current"] = current
        if self._volumes:
            features["volume_acceleration_1"] = current - self._volumes[-1]
        else:
            quality_flags.add("warmup:volume_acceleration_1")
        if len(self._volumes) >= 19:
            recent_mean = _mean(self._volumes)
            if recent_mean > 0:
                features["volume_relative_20"] = current / recent_mean
            else:
                quality_flags.add("missing:positive_recent_volume")
        else:
            quality_flags.add("warmup:volume_relative_20")
        self._volumes.append(current)

    def _update_spread(
        self, event: MarketEvent, features: dict[str, float], quality_flags: set[str]
    ) -> None:
        if _finite(event.bid) and _finite(event.ask) and event.bid > 0 and event.ask >= event.bid:
            features["spread"] = float(event.ask) - float(event.bid)
        else:
            quality_flags.add("missing:spread")

    def _update_microstructure(
        self,
        timestamp: datetime,
        price: float,
        features: dict[str, float],
        quality_flags: set[str],
    ) -> None:
        direction = 0
        if len(self._prices) >= 2:
            previous_price = self._prices[-2][1]
            direction = 1 if price > previous_price else -1 if price < previous_price else 0
        self._ticks.append((timestamp, price, direction))
        if len(self._ticks) < 10:
            quality_flags.add("warmup:microstructure_10")
            return
        first_timestamp = self._ticks[0][0]
        elapsed = (timestamp - first_timestamp).total_seconds()
        if elapsed <= 0:
            quality_flags.add("missing:elapsed_time")
            return
        directions = [item[2] for item in self._ticks]
        up = sum(item > 0 for item in directions)
        down = sum(item < 0 for item in directions)
        features["tick_rate_10"] = (len(self._ticks) - 1) / elapsed
        features["tick_velocity_10"] = sum(directions) / elapsed
        features["up_down_balance_10"] = (up - down) / len(directions)
        directional = up + down
        features["tick_imbalance_10"] = (up - down) / directional if directional else 0.0

    def _update_volatility(self, features: dict[str, float], quality_flags: set[str]) -> None:
        if len(self._returns) >= 9:
            mean_return = sum(self._returns) / len(self._returns)
            variance = sum((value - mean_return) ** 2 for value in self._returns) / (
                len(self._returns) - 1
            )
            features["realized_volatility_10"] = math.sqrt(variance)
        else:
            quality_flags.add("warmup:realized_volatility_10")
        if len(self._prices) >= 10:
            values = [price for _, price in self._prices]
            features["recent_range_10"] = max(values) - min(values)
        else:
            quality_flags.add("warmup:recent_range_10")
