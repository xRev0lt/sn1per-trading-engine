"""Deterministic, causal market-state derivation from the live market contract."""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from ..domain import FeatureSnapshot, MarketEvent
from ..features import FeatureEngine

MARKET_STATE_SCHEMA_VERSION = "market-state-v1"


@dataclass(frozen=True, slots=True)
class BarSnapshot:
    timeframe: str
    bucket_start_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    tick_count: int
    complete: bool


@dataclass(frozen=True, slots=True)
class MarketState:
    timestamp_utc: datetime
    schema_version: str
    session_id: str | None
    features: dict[str, float]
    concepts: dict[str, str]
    scales: tuple[BarSnapshot, ...]
    quality_flags: frozenset[str]
    state_id: str

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "features": dict(self.features),
            "concepts": dict(self.concepts),
            "scales": [
                {
                    "timeframe": bar.timeframe,
                    "bucket_start_utc": bar.bucket_start_utc.isoformat(),
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                    "tick_count": bar.tick_count,
                    "complete": bar.complete,
                }
                for bar in self.scales
            ],
            "quality_flags": sorted(self.quality_flags),
            "state_id": self.state_id,
        }


@dataclass
class _Bar:
    timeframe: str
    bucket_start_utc: datetime
    opened: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    tick_count: int = 0

    def update(self, price: float, volume: float) -> None:
        self.high = max(self.high, price)
        self.low = min(self.low, price)
        self.close = price
        self.volume += max(0.0, volume)
        self.tick_count += 1

    def snapshot(self, complete: bool) -> BarSnapshot:
        return BarSnapshot(
            self.timeframe,
            self.bucket_start_utc,
            self.opened,
            self.high,
            self.low,
            self.close,
            self.volume,
            self.tick_count,
            complete,
        )


def _price(event: MarketEvent) -> float | None:
    for value in (event.last, (event.bid + event.ask) / 2, event.bid, event.ask):
        if value is not None and math.isfinite(float(value)) and float(value) > 0:
            return float(value)
    return None


def _bucket(timestamp: datetime, seconds: int) -> datetime:
    epoch = int(timestamp.astimezone(timezone.utc).timestamp())
    return datetime.fromtimestamp(epoch - epoch % seconds, tz=timezone.utc)


def _sign(value: float, threshold: float = 0.0) -> str:
    return "UP" if value > threshold else "DOWN" if value < -threshold else "BALANCED"


class CausalMarketStateBuilder:
    """Build one state per event from current and previously observed information."""

    def __init__(self) -> None:
        self._engine = FeatureEngine("features-v0")
        self._session_id: str | None = None
        self._last_timestamp: datetime | None = None
        self._active: dict[str, _Bar] = {}
        self._completed: dict[str, deque[_Bar]] = {"5s": deque(maxlen=30), "1m": deque(maxlen=30)}
        self._velocities: deque[float] = deque(maxlen=3)

    def update(self, event: MarketEvent, snapshot: FeatureSnapshot | None = None) -> MarketState:
        if event.timestamp_utc.tzinfo is None:
            raise ValueError("market-state events must be timezone-aware")
        timestamp = event.timestamp_utc.astimezone(timezone.utc)
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("market-state events must be chronological")
        session_id = event.market_session_id or event.session_id
        if self._session_id is not None and session_id != self._session_id:
            self._engine = FeatureEngine("features-v0")
            self._active.clear()
            for bars in self._completed.values():
                bars.clear()
            self._velocities.clear()
        self._session_id = session_id
        self._last_timestamp = timestamp
        price = _price(event)
        if price is None:
            return self._empty_state(timestamp, session_id, "missing:price")
        if snapshot is not None:
            snapshot_timestamp = snapshot.timestamp_utc.astimezone(timezone.utc)
            if snapshot_timestamp != timestamp:
                raise ValueError("provided feature snapshot must match event timestamp")
        effective_snapshot = snapshot or self._engine.update(event)
        current: dict[str, BarSnapshot] = {}
        for timeframe, seconds in (("5s", 5), ("1m", 60)):
            bucket = _bucket(timestamp, seconds)
            previous = self._active.get(timeframe)
            if previous is not None and previous.bucket_start_utc != bucket:
                self._completed[timeframe].append(previous)
                previous = None
            if previous is None:
                previous = _Bar(timeframe, bucket, price, price, price, price)
                self._active[timeframe] = previous
            previous.update(price, event.volume)
            current[timeframe] = previous.snapshot(complete=False)

        features = {
            str(key): float(value)
            for key, value in effective_snapshot.numeric_features.items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
        velocity = features.get("price_velocity_1", 0.0)
        self._velocities.append(velocity)
        acceleration = (
            self._velocities[-1] - self._velocities[-2] if len(self._velocities) >= 2 else 0.0
        )
        features.update(
            {
                "price_velocity": velocity,
                "price_acceleration": acceleration,
                "realized_volatility": features.get("realized_volatility_10", 0.0),
                "relative_activity": features.get("volume_relative_20", 0.0),
                "tick_imbalance": features.get("tick_imbalance_10", 0.0),
            }
        )
        ema9 = features.get("ema_9")
        ema20 = features.get("ema_20")
        ema50 = features.get("ema_50")
        ema_ordering = (
            1.0
            if ema9 is not None and ema20 is not None and ema50 is not None and ema9 > ema20 > ema50
            else -1.0
            if ema9 is not None and ema20 is not None and ema50 is not None and ema9 < ema20 < ema50
            else 0.0
        )
        trend_strength = (
            sum(
                (
                    ema_ordering,
                    math.copysign(1.0, features.get("ema_9_20_spread", 0.0))
                    if features.get("ema_9_20_spread", 0.0)
                    else 0.0,
                    math.copysign(1.0, features.get("ema_20_50_spread", 0.0))
                    if features.get("ema_20_50_spread", 0.0)
                    else 0.0,
                    1.0
                    if features.get("momentum_5", 0.0) > 0
                    else -1.0
                    if features.get("momentum_5", 0.0) < 0
                    else 0.0,
                )
            )
            / 4.0
        )
        features["ema_ordering"] = ema_ordering
        features["trend_strength"] = float(trend_strength)
        for timeframe, bar in current.items():
            prefix = "micro_5s" if timeframe == "5s" else "m1"
            previous = self._completed[timeframe][-1] if self._completed[timeframe] else None
            range_value = max(bar.high - bar.low, 1e-9)
            features.update(
                {
                    f"{prefix}_range": range_value,
                    f"{prefix}_body": bar.close - bar.open,
                    f"{prefix}_close_location": (bar.close - bar.low) / range_value,
                    f"{prefix}_upper_wick": bar.high - max(bar.open, bar.close),
                    f"{prefix}_lower_wick": min(bar.open, bar.close) - bar.low,
                    f"{prefix}_partial": 1.0,
                    f"{prefix}_breakout": float(
                        previous is not None
                        and (bar.close > previous.high or bar.close < previous.low)
                    ),
                    f"{prefix}_failure": float(
                        previous is not None
                        and (
                            (bar.high > previous.high and bar.close <= previous.high)
                            or (bar.low < previous.low and bar.close >= previous.low)
                        )
                    ),
                }
            )
            if previous is not None:
                features[f"{prefix}_range_change"] = range_value / max(
                    previous.high - previous.low, 1e-9
                )
                features[f"{prefix}_pullback"] = float(
                    (previous.close > previous.opened and bar.close < previous.close)
                    or (previous.close < previous.opened and bar.close > previous.close)
                )
            else:
                features[f"{prefix}_range_change"] = 1.0
                features[f"{prefix}_pullback"] = 0.0

        trend = features.get("trend_strength", 0.0)
        concepts = {
            "direction": _sign(
                features.get(
                    "momentum_5", features.get("price_velocity", features.get("micro_5s_body", 0.0))
                )
            ),
            "trend": "TRENDING_UP"
            if trend > 0.25
            else "TRENDING_DOWN"
            if trend < -0.25
            else "BALANCED",
            "range": "EXPANDING"
            if features.get("micro_5s_range_change", 1.0) > 1.25
            else "COMPRESSING"
            if features.get("micro_5s_range_change", 1.0) < 0.8
            else "STABLE",
            "velocity": _sign(velocity),
            "acceleration": _sign(acceleration),
            "vwap_relation": _sign(features.get("price_to_vwap", 0.0)),
            "ema_structure": "ALIGNED_UP"
            if features.get("ema_ordering", 0.0) > 0
            else "ALIGNED_DOWN"
            if features.get("ema_ordering", 0.0) < 0
            else "MIXED",
            "activity": "HIGH"
            if features.get("relative_activity", 0.0) >= 1.5
            else "LOW"
            if 0 < features.get("relative_activity", 0.0) < 0.67
            else "NORMAL",
            "volatility": "HIGH" if features.get("realized_volatility", 0.0) > 0 else "OBSERVING",
            "breakout": "BREAKOUT" if features.get("micro_5s_breakout", 0.0) else "NONE",
            "pullback": "PULLBACK" if features.get("micro_5s_pullback", 0.0) else "NONE",
            "failure": "FAILURE" if features.get("micro_5s_failure", 0.0) else "NONE",
        }
        quality = set(effective_snapshot.quality_flags)
        # Market learning is independent of intraday-session context. The
        # existing V1 engine reports that context as missing when used here.
        quality.discard("missing:session_context")
        quality.discard("missing:time_baseline")
        signature = "|".join(f"{key}={concepts[key]}" for key in sorted(concepts))
        state_id = hashlib.sha256(
            f"{MARKET_STATE_SCHEMA_VERSION}|{signature}".encode()
        ).hexdigest()[:20]
        scale_snapshots = tuple(
            snapshot
            for timeframe in ("5s", "1m")
            for snapshot in (
                (
                    self._completed[timeframe][-1].snapshot(complete=True),
                    current[timeframe],
                )
                if self._completed[timeframe]
                else (current[timeframe],)
            )
        )
        return MarketState(
            timestamp,
            MARKET_STATE_SCHEMA_VERSION,
            session_id,
            features,
            concepts,
            scale_snapshots,
            frozenset(sorted(quality)),
            state_id,
        )

    def _empty_state(self, timestamp: datetime, session_id: str | None, flag: str) -> MarketState:
        concepts = {"direction": "UNKNOWN", "trend": "UNKNOWN"}
        state_id = hashlib.sha256(f"{MARKET_STATE_SCHEMA_VERSION}|UNKNOWN".encode()).hexdigest()[
            :20
        ]
        return MarketState(
            timestamp,
            MARKET_STATE_SCHEMA_VERSION,
            session_id,
            {},
            concepts,
            (),
            frozenset({flag}),
            state_id,
        )


def build_market_states(
    events: Iterable[MarketEvent], snapshots: Iterable[FeatureSnapshot] | None = None
) -> tuple[MarketState, ...]:
    builder = CausalMarketStateBuilder()
    snapshot_iter = iter(snapshots) if snapshots is not None else None
    output = []
    for event in events:
        output.append(
            builder.update(event, next(snapshot_iter) if snapshot_iter is not None else None)
        )
    return tuple(output)
