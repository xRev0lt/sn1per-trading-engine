"""Typed contracts for the staged Intelligence V2 pipeline.

These contracts are intentionally separate from the V0/V1 ``Prediction``
contract.  They describe the boundary that a future implementation may use;
they do not train, load, or change any model.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping, Protocol

from .contracts import (
    DecisionSide,
    ExplanationContribution,
    ExplanationFeatureGroup,
    FeatureSnapshot,
    GroupedContribution,
)


class FeatureOwnership(StrEnum):
    """The only permitted V2 owner for a features-v1 feature."""

    DIRECTIONAL = "DIRECTIONAL"
    CONFIDENCE_CONTEXT = "CONFIDENCE_CONTEXT"
    SHARED = "SHARED"


class DirectionalSide(StrEnum):
    """Direction emitted by the V2 Directional Core."""

    LONG = "LONG"
    SHORT = "SHORT"
    UNCERTAIN = "UNCERTAIN"


class ConfidenceQualityState(StrEnum):
    """Deterministic quality band emitted without any side implication."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class OpportunityQualityState(StrEnum):
    """Legacy quality scale retained for earlier V2 serialized artifacts."""

    POOR = "POOR"
    FAIR = "FAIR"
    GOOD = "GOOD"
    STRONG = "STRONG"


class FusionState(StrEnum):
    """Legacy fusion state retained for earlier V2 serialized artifacts."""

    UNCERTAIN_DIRECTION = "UNCERTAIN_DIRECTION"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    CONFIDENCE_NEUTRAL = "CONFIDENCE_NEUTRAL"
    CONFIDENCE_SUPPORTED = "CONFIDENCE_SUPPORTED"


class OpportunityState(StrEnum):
    """Actionability derived from directional state and setup-quality band."""

    NO_DIRECTION = "NO_DIRECTION"
    LOW_QUALITY = "LOW_QUALITY"
    ELIGIBLE = "ELIGIBLE"
    HIGH_QUALITY = "HIGH_QUALITY"


FUSION_SCHEMA_VERSION = "fusion-v2"
FUSION_FORMULA = (
    "p_long=p_long_core; p_short=p_short_core; model_signal=NONE for NO_DIRECTION or LOW_QUALITY"
)
LEGACY_FUSION_SCHEMA_VERSION = "fusion-v1"
LEGACY_FUSION_FORMULA = (
    "p_final=clip(0.5+(p_core-0.5)*(0.5+confidence),0,1); UNCERTAIN=>p_long=p_short=0.5"
)


# This is the V2 architecture register for the current V1 feature names.
# Keep this mapping explicit: an omitted feature is an architecture error,
# not an invitation for both stages to consume it.
V1_FEATURE_OWNERSHIP: dict[str, FeatureOwnership] = {
    "return_1": FeatureOwnership.DIRECTIONAL,
    "return_5": FeatureOwnership.DIRECTIONAL,
    "momentum_5_norm": FeatureOwnership.DIRECTIONAL,
    "price_velocity_1_norm": FeatureOwnership.DIRECTIONAL,
    "distance_to_recent_high_10_norm": FeatureOwnership.DIRECTIONAL,
    "distance_to_recent_low_10_norm": FeatureOwnership.DIRECTIONAL,
    "price_to_ema_9_norm": FeatureOwnership.DIRECTIONAL,
    "price_to_ema_20_norm": FeatureOwnership.DIRECTIONAL,
    "price_to_ema_50_norm": FeatureOwnership.DIRECTIONAL,
    "ema_9_20_spread_norm": FeatureOwnership.DIRECTIONAL,
    "ema_20_50_spread_norm": FeatureOwnership.DIRECTIONAL,
    "ema_9_slope_norm": FeatureOwnership.DIRECTIONAL,
    "ema_20_slope_norm": FeatureOwnership.DIRECTIONAL,
    "ema_50_slope_norm": FeatureOwnership.DIRECTIONAL,
    "ema_ordering": FeatureOwnership.DIRECTIONAL,
    "trend_persistence_10": FeatureOwnership.DIRECTIONAL,
    "price_to_vwap_norm": FeatureOwnership.DIRECTIONAL,
    "vwap_slope_norm": FeatureOwnership.DIRECTIONAL,
    "hh_hl_lh_ll": FeatureOwnership.DIRECTIONAL,
    "trend_strength": FeatureOwnership.DIRECTIONAL,
    "body_size_norm": FeatureOwnership.CONFIDENCE_CONTEXT,
    "candle_range_norm": FeatureOwnership.CONFIDENCE_CONTEXT,
    "upper_wick_norm": FeatureOwnership.CONFIDENCE_CONTEXT,
    "lower_wick_norm": FeatureOwnership.CONFIDENCE_CONTEXT,
    "body_range_ratio": FeatureOwnership.CONFIDENCE_CONTEXT,
    "close_position_in_range": FeatureOwnership.CONFIDENCE_CONTEXT,
    "candle_direction": FeatureOwnership.CONFIDENCE_CONTEXT,
    "range_expansion": FeatureOwnership.CONFIDENCE_CONTEXT,
    "consecutive_direction": FeatureOwnership.CONFIDENCE_CONTEXT,
    "breakout_rejection": FeatureOwnership.CONFIDENCE_CONTEXT,
    "pullback_depth_norm": FeatureOwnership.CONFIDENCE_CONTEXT,
    "candle_range_vs_volatility": FeatureOwnership.CONFIDENCE_CONTEXT,
    "candle_sequence_direction": FeatureOwnership.CONFIDENCE_CONTEXT,
    "candle_sequence_consistency": FeatureOwnership.CONFIDENCE_CONTEXT,
    "volume_relative_20": FeatureOwnership.CONFIDENCE_CONTEXT,
    "volume_acceleration_1_norm": FeatureOwnership.CONFIDENCE_CONTEXT,
    "spread_norm": FeatureOwnership.CONFIDENCE_CONTEXT,
    "tick_rate_10": FeatureOwnership.CONFIDENCE_CONTEXT,
    "tick_velocity_10": FeatureOwnership.CONFIDENCE_CONTEXT,
    "up_down_balance_10": FeatureOwnership.CONFIDENCE_CONTEXT,
    "tick_imbalance_10": FeatureOwnership.CONFIDENCE_CONTEXT,
    "realized_volatility_10": FeatureOwnership.CONFIDENCE_CONTEXT,
    "volatility_regime": FeatureOwnership.CONFIDENCE_CONTEXT,
    "compression_expansion": FeatureOwnership.CONFIDENCE_CONTEXT,
    "minutes_since_session_open": FeatureOwnership.CONFIDENCE_CONTEXT,
    "minutes_to_session_close": FeatureOwnership.CONFIDENCE_CONTEXT,
    "normalized_session_progress": FeatureOwnership.CONFIDENCE_CONTEXT,
    "session_progress_sin": FeatureOwnership.CONFIDENCE_CONTEXT,
    "session_progress_cos": FeatureOwnership.CONFIDENCE_CONTEXT,
    "relative_tick_rate_by_time": FeatureOwnership.CONFIDENCE_CONTEXT,
    "relative_volume_by_time": FeatureOwnership.CONFIDENCE_CONTEXT,
    "relative_volatility_by_time": FeatureOwnership.CONFIDENCE_CONTEXT,
    "relative_range_by_time": FeatureOwnership.CONFIDENCE_CONTEXT,
    "relative_spread_by_time": FeatureOwnership.CONFIDENCE_CONTEXT,
    "liquidity_activity_regime": FeatureOwnership.CONFIDENCE_CONTEXT,
}

V1_DIRECTIONAL_FEATURE_NAMES = tuple(
    sorted(
        name
        for name, owner in V1_FEATURE_OWNERSHIP.items()
        if owner is FeatureOwnership.DIRECTIONAL
    )
)
V1_CONFIDENCE_CONTEXT_FEATURE_NAMES = tuple(
    sorted(
        name
        for name, owner in V1_FEATURE_OWNERSHIP.items()
        if owner is FeatureOwnership.CONFIDENCE_CONTEXT
    )
)
V1_SHARED_FEATURE_NAMES = tuple(
    sorted(name for name, owner in V1_FEATURE_OWNERSHIP.items() if owner is FeatureOwnership.SHARED)
)
DIRECTIONAL_FEATURE_NAMES = V1_DIRECTIONAL_FEATURE_NAMES
CONFIDENCE_CONTEXT_FEATURE_NAMES = V1_CONFIDENCE_CONTEXT_FEATURE_NAMES


def feature_names_for_owner(owner: FeatureOwnership) -> tuple[str, ...]:
    """Return the stable, sorted feature list assigned to one V2 owner."""
    return tuple(sorted(name for name, value in V1_FEATURE_OWNERSHIP.items() if value is owner))


def _utc(timestamp: datetime, field_name: str) -> datetime:
    if timestamp.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return timestamp.astimezone(timezone.utc)


def _bounded(value: float, field_name: str) -> None:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{field_name} must be finite and between zero and one")


def _json(data: Mapping[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True, slots=True)
class FeatureDriver:
    """A traceable feature-level driver owned by exactly one stage."""

    feature_name: str
    value: float
    contribution: float | None = None
    rationale: str | None = None

    def __post_init__(self) -> None:
        if not self.feature_name:
            raise ValueError("driver feature name must not be empty")
        if not math.isfinite(self.value):
            raise ValueError("driver value must be finite")
        if self.contribution is not None and not math.isfinite(self.contribution):
            raise ValueError("driver contribution must be finite")

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "value": self.value,
            "contribution": self.contribution,
            "rationale": self.rationale,
        }

    def to_json(self) -> str:
        return _json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureDriver":
        return cls(
            str(data["feature_name"]),
            float(data["value"]),
            None if data.get("contribution") is None else float(data["contribution"]),
            None if data.get("rationale") is None else str(data["rationale"]),
        )


@dataclass(frozen=True, slots=True)
class _FeatureView:
    """Immutable, owner-restricted view over one V1 snapshot."""

    timestamp_utc: datetime
    prediction_id: str
    features: Mapping[str, float] = field(default_factory=dict)
    feature_schema_version: str = "features-v1"
    quality_flags: frozenset[str] = frozenset()

    _owner: FeatureOwnership = FeatureOwnership.SHARED

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", _utc(self.timestamp_utc, "timestamp_utc"))
        if not self.prediction_id:
            raise ValueError("prediction_id must not be empty")
        if self.feature_schema_version != "features-v1":
            raise ValueError("Intelligence V2 feature views require features-v1")
        allowed = set(feature_names_for_owner(self._owner))
        normalized: dict[str, float] = {}
        for name, value in self.features.items():
            if name not in allowed:
                raise ValueError(f"{name!r} is not owned by {self._owner.value}")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"feature {name!r} must be finite")
            normalized[str(name)] = numeric
        object.__setattr__(self, "features", MappingProxyType(dict(sorted(normalized.items()))))
        object.__setattr__(self, "quality_flags", frozenset(sorted(self.quality_flags)))

    @property
    def numeric_features(self) -> Mapping[str, float]:
        """Compatibility-style name for consumers that work with snapshots."""
        return self.features

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "prediction_id": self.prediction_id,
            "feature_schema_version": self.feature_schema_version,
            "features": dict(sorted(self.features.items())),
            "quality_flags": sorted(self.quality_flags),
            "owner": self._owner.value,
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


@dataclass(frozen=True, slots=True)
class DirectionalFeatureSet(_FeatureView):
    """Only trend, momentum, VWAP, and directional price-structure evidence."""

    _owner: FeatureOwnership = field(default=FeatureOwnership.DIRECTIONAL, init=False)


@dataclass(frozen=True, slots=True)
class ConfidenceContextFeatureSet(_FeatureView):
    """Only setup-quality, regime, liquidity, and session-context evidence."""

    _owner: FeatureOwnership = field(default=FeatureOwnership.CONFIDENCE_CONTEXT, init=False)


def intelligence_v2_prediction_id(snapshot: FeatureSnapshot) -> str:
    """Build a stable branch identity from one immutable market snapshot."""
    material = _json(
        {
            "timestamp_utc": snapshot.timestamp_utc.astimezone(timezone.utc).isoformat(),
            "feature_schema_version": snapshot.feature_schema_version,
            "numeric_features": dict(sorted(snapshot.numeric_features.items())),
            "context_features": dict(sorted(snapshot.context_features.items())),
            "quality_flags": sorted(snapshot.quality_flags),
        }
    )
    return "iv2-pred-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def feature_views_from_snapshot(
    snapshot: FeatureSnapshot, prediction_id: str | None = None
) -> tuple[DirectionalFeatureSet, ConfidenceContextFeatureSet]:
    """Partition a V1 snapshot without allowing either stage to cross-read it."""
    if snapshot.feature_schema_version != "features-v1":
        raise ValueError("Intelligence V2 views require a features-v1 snapshot")
    identity = prediction_id or intelligence_v2_prediction_id(snapshot)
    values = snapshot.numeric_features
    return (
        DirectionalFeatureSet(
            snapshot.timestamp_utc,
            identity,
            {name: values[name] for name in V1_DIRECTIONAL_FEATURE_NAMES if name in values},
            snapshot.feature_schema_version,
            snapshot.quality_flags,
        ),
        ConfidenceContextFeatureSet(
            snapshot.timestamp_utc,
            identity,
            {name: values[name] for name in V1_CONFIDENCE_CONTEXT_FEATURE_NAMES if name in values},
            snapshot.feature_schema_version,
            snapshot.quality_flags,
        ),
    )


@dataclass(frozen=True, slots=True)
class DirectionalPrediction:
    """Output of the directional core; it alone is allowed to carry direction."""

    prediction_id: str
    timestamp_utc: datetime
    p_long_core: float
    p_short_core: float
    directional_edge: float
    direction: DirectionalSide
    directional_strength: float
    directional_drivers: tuple[FeatureDriver, ...] = ()
    model_id: str | None = None
    feature_schema_version: str | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", _utc(self.timestamp_utc, "timestamp_utc"))
        object.__setattr__(self, "direction", _directional_side(self.direction))
        if not self.prediction_id:
            raise ValueError("prediction_id must not be empty")
        _bounded(self.p_long_core, "p_long_core")
        _bounded(self.p_short_core, "p_short_core")
        if not math.isfinite(self.directional_edge) or not math.isclose(
            self.directional_edge,
            self.p_long_core - self.p_short_core,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("directional_edge must equal p_long_core minus p_short_core")
        _bounded(self.directional_strength, "directional_strength")
        if self.direction is DirectionalSide.LONG and self.directional_edge <= 0:
            raise ValueError("LONG requires positive directional edge")
        if self.direction is DirectionalSide.SHORT and self.directional_edge >= 0:
            raise ValueError("SHORT requires negative directional edge")
        if self.direction is DirectionalSide.UNCERTAIN and self.directional_strength != 0:
            raise ValueError("uncertain direction must have zero directional strength")
        if self.direction is not DirectionalSide.UNCERTAIN and not self.directional_drivers:
            raise ValueError("a directional output requires directional drivers")
        for driver in self.directional_drivers:
            if V1_FEATURE_OWNERSHIP.get(driver.feature_name) is not FeatureOwnership.DIRECTIONAL:
                raise ValueError("directional drivers must be directionally owned features")
        object.__setattr__(self, "directional_drivers", tuple(self.directional_drivers))

    @property
    def timestamp(self) -> datetime:
        return self.timestamp_utc

    def to_dict(self) -> dict[str, object]:
        return {
            "prediction_id": self.prediction_id,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "p_long_core": self.p_long_core,
            "p_short_core": self.p_short_core,
            "directional_edge": self.directional_edge,
            "direction": self.direction.value,
            "directional_strength": self.directional_strength,
            "directional_drivers": [driver.to_dict() for driver in self.directional_drivers],
            "model_id": self.model_id,
            "feature_schema_version": self.feature_schema_version,
            "model_version": self.model_version,
        }

    def to_json(self) -> str:
        return _json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DirectionalPrediction":
        timestamp = data["timestamp_utc"] if "timestamp_utc" in data else data["timestamp"]
        return cls(
            str(data["prediction_id"]),
            datetime.fromisoformat(str(timestamp)),
            float(data["p_long_core"]),
            float(data["p_short_core"]),
            float(data["directional_edge"]),
            _directional_side(data["direction"]),
            float(data["directional_strength"]),
            tuple(FeatureDriver.from_dict(item) for item in data.get("directional_drivers", ())),
            data.get("model_id"),
            data.get("feature_schema_version"),
            data.get("model_version"),
        )


@dataclass(frozen=True, slots=True)
class SetupConfidence:
    """Output of the context engine; it contains quality, never direction."""

    prediction_id: str
    timestamp_utc: datetime
    confidence: float
    opportunity_quality: float
    market_regime: str
    volume_quality: float
    liquidity_quality: float
    candle_quality: float
    microstructure_quality: float
    volatility_quality: float
    session_context_quality: float
    confidence_drivers: tuple[FeatureDriver, ...] = ()
    quality_state: ConfidenceQualityState = ConfidenceQualityState.MEDIUM
    model_id: str | None = None
    feature_schema_version: str | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", _utc(self.timestamp_utc, "timestamp_utc"))
        if not self.prediction_id:
            raise ValueError("prediction_id must not be empty")
        if not self.market_regime:
            raise ValueError("market_regime must not be empty")
        object.__setattr__(self, "quality_state", ConfidenceQualityState(self.quality_state))
        for name in (
            "confidence",
            "opportunity_quality",
            "volume_quality",
            "liquidity_quality",
            "candle_quality",
            "microstructure_quality",
            "volatility_quality",
            "session_context_quality",
        ):
            _bounded(float(getattr(self, name)), name)
        object.__setattr__(self, "quality_state", _confidence_quality_state(self.confidence))
        for driver in self.confidence_drivers:
            if (
                V1_FEATURE_OWNERSHIP.get(driver.feature_name)
                is not FeatureOwnership.CONFIDENCE_CONTEXT
            ):
                raise ValueError("confidence drivers must be confidence/context-owned features")
        object.__setattr__(self, "confidence_drivers", tuple(self.confidence_drivers))

    @property
    def timestamp(self) -> datetime:
        return self.timestamp_utc

    def to_dict(self) -> dict[str, object]:
        return {
            "prediction_id": self.prediction_id,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "confidence": self.confidence,
            "opportunity_quality": self.opportunity_quality,
            "market_regime": self.market_regime,
            "volume_quality": self.volume_quality,
            "liquidity_quality": self.liquidity_quality,
            "candle_quality": self.candle_quality,
            "microstructure_quality": self.microstructure_quality,
            "volatility_quality": self.volatility_quality,
            "session_context_quality": self.session_context_quality,
            "confidence_drivers": [driver.to_dict() for driver in self.confidence_drivers],
            "quality_state": self.quality_state.value,
            "model_id": self.model_id,
            "feature_schema_version": self.feature_schema_version,
            "model_version": self.model_version,
        }

    def to_json(self) -> str:
        return _json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SetupConfidence":
        timestamp = data["timestamp_utc"] if "timestamp_utc" in data else data["timestamp"]
        return cls(
            str(data["prediction_id"]),
            datetime.fromisoformat(str(timestamp)),
            float(data["confidence"]),
            float(data["opportunity_quality"]),
            str(data["market_regime"]),
            *(
                float(data[name])
                for name in (
                    "volume_quality",
                    "liquidity_quality",
                    "candle_quality",
                    "microstructure_quality",
                    "volatility_quality",
                    "session_context_quality",
                )
            ),
            tuple(FeatureDriver.from_dict(item) for item in data.get("confidence_drivers", ())),
            ConfidenceQualityState(str(data.get("quality_state", "MEDIUM"))),
            data.get("model_id"),
            data.get("feature_schema_version"),
            data.get("model_version"),
        )


@dataclass(frozen=True, slots=True)
class FusionProvenance:
    """Model and formula provenance for a candidate fusion result."""

    directional_model_id: str | None = None
    confidence_model_id: str | None = None
    fusion_schema_version: str = FUSION_SCHEMA_VERSION
    formula: str = FUSION_FORMULA

    def __post_init__(self) -> None:
        supported = {
            (FUSION_SCHEMA_VERSION, FUSION_FORMULA),
            (LEGACY_FUSION_SCHEMA_VERSION, LEGACY_FUSION_FORMULA),
        }
        if (self.fusion_schema_version, self.formula) not in supported:
            raise ValueError("unsupported fusion schema or formula")

    def to_dict(self) -> dict[str, object]:
        return {
            "directional_model_id": self.directional_model_id,
            "confidence_model_id": self.confidence_model_id,
            "fusion_schema_version": self.fusion_schema_version,
            "formula": self.formula,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FusionProvenance":
        return cls(
            data.get("directional_model_id"),
            data.get("confidence_model_id"),
            str(data.get("fusion_schema_version", LEGACY_FUSION_SCHEMA_VERSION)),
            str(data.get("formula", LEGACY_FUSION_FORMULA)),
        )


@dataclass(frozen=True, slots=True)
class FusionEvidence:
    """Read-model-ready evidence kept separate by producing stage."""

    directional_drivers: tuple[FeatureDriver, ...]
    directional_group_contributions: tuple[GroupedContribution, ...]
    confidence_drivers: tuple[FeatureDriver, ...]
    confidence_group_contributions: tuple[GroupedContribution, ...]
    pre_fusion_p_long: float
    pre_fusion_p_short: float
    post_fusion_p_long: float
    post_fusion_p_short: float
    confidence_delta_long: float
    confidence_delta_short: float
    final_direction: DirectionalSide

    def to_dict(self) -> dict[str, object]:
        return {
            "directional_drivers": [item.to_dict() for item in self.directional_drivers],
            "directional_group_contributions": [
                item.to_dict() for item in self.directional_group_contributions
            ],
            "confidence_drivers": [item.to_dict() for item in self.confidence_drivers],
            "confidence_group_contributions": [
                item.to_dict() for item in self.confidence_group_contributions
            ],
            "pre_fusion_p_long": self.pre_fusion_p_long,
            "pre_fusion_p_short": self.pre_fusion_p_short,
            "post_fusion_p_long": self.post_fusion_p_long,
            "post_fusion_p_short": self.post_fusion_p_short,
            "confidence_delta_long": self.confidence_delta_long,
            "confidence_delta_short": self.confidence_delta_short,
            "final_direction": self.final_direction.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FusionEvidence":
        return cls(
            tuple(FeatureDriver.from_dict(item) for item in data.get("directional_drivers", ())),
            tuple(
                GroupedContribution.from_dict(item)
                for item in data.get("directional_group_contributions", ())
            ),
            tuple(FeatureDriver.from_dict(item) for item in data.get("confidence_drivers", ())),
            tuple(
                GroupedContribution.from_dict(item)
                for item in data.get("confidence_group_contributions", ())
            ),
            float(data["pre_fusion_p_long"]),
            float(data["pre_fusion_p_short"]),
            float(data["post_fusion_p_long"]),
            float(data["post_fusion_p_short"]),
            float(data["confidence_delta_long"]),
            float(data["confidence_delta_short"]),
            _directional_side(data["final_direction"]),
        )


@dataclass(frozen=True, slots=True)
class FusedPrediction:
    """Fusion output; it is input to Strategy and is not an action."""

    prediction_id: str
    timestamp_utc: datetime
    directional_prediction: DirectionalPrediction
    confidence_reference: SetupConfidence
    p_long: float
    p_short: float
    edge: float
    direction: DirectionalSide
    setup_confidence: float
    opportunity_quality: float
    model_signal: DecisionSide
    fusion_state: FusionState = FusionState.CONFIDENCE_NEUTRAL
    opportunity_quality_state: OpportunityQualityState = OpportunityQualityState.FAIR
    provenance: FusionProvenance = field(default_factory=FusionProvenance)
    evidence: FusionEvidence | None = None
    opportunity_state: OpportunityState = OpportunityState.ELIGIBLE
    eligibility_reason: str = "medium_setup_quality"

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", _utc(self.timestamp_utc, "timestamp_utc"))
        object.__setattr__(self, "direction", _directional_side(self.direction))
        object.__setattr__(self, "model_signal", _decision_side(self.model_signal))
        object.__setattr__(self, "fusion_state", FusionState(self.fusion_state))
        object.__setattr__(
            self,
            "opportunity_quality_state",
            OpportunityQualityState(self.opportunity_quality_state),
        )
        object.__setattr__(self, "opportunity_state", OpportunityState(self.opportunity_state))
        if self.prediction_id != self.directional_prediction.prediction_id:
            raise ValueError("fused and directional prediction ids must match")
        if self.prediction_id != self.confidence_reference.prediction_id:
            raise ValueError("fused and confidence ids must match")
        if self.timestamp_utc != self.directional_prediction.timestamp_utc:
            raise ValueError("fused and directional timestamps must match")
        if self.timestamp_utc != self.confidence_reference.timestamp_utc:
            raise ValueError("fused and confidence timestamps must match")
        _bounded(self.p_long, "p_long")
        _bounded(self.p_short, "p_short")
        if not math.isclose(self.edge, self.p_long - self.p_short, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("edge must equal p_long minus p_short")
        _bounded(self.setup_confidence, "setup_confidence")
        _bounded(self.opportunity_quality, "opportunity_quality")
        if not math.isclose(
            self.setup_confidence,
            self.confidence_reference.confidence,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("fused setup confidence must match its confidence reference")
        if not math.isclose(
            self.opportunity_quality,
            self.confidence_reference.opportunity_quality,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("fused opportunity quality must match its confidence reference")
        if self.direction is not self.directional_prediction.direction:
            raise ValueError("fusion cannot replace the directional core direction")
        if self.provenance.fusion_schema_version == FUSION_SCHEMA_VERSION:
            if not math.isclose(
                self.p_long,
                self.p_long_core,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ) or not math.isclose(
                self.p_short,
                self.p_short_core,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError("V2 fusion must preserve directional probabilities")
            expected_state = _opportunity_state(self.direction, self.confidence_band)
            expected_signal = _model_signal(self.direction, expected_state)
            if self.opportunity_state is not expected_state:
                raise ValueError("opportunity_state must match direction and confidence band")
            if self.model_signal is not expected_signal:
                raise ValueError("model_signal must match opportunity eligibility")
            if not self.eligibility_reason:
                raise ValueError("eligibility_reason must not be empty")
        if self.evidence is None:
            object.__setattr__(self, "evidence", _default_fusion_evidence(self))

    @property
    def timestamp(self) -> datetime:
        return self.timestamp_utc

    @property
    def directional_prediction_reference(self) -> DirectionalPrediction:
        return self.directional_prediction

    @property
    def setup_confidence_reference(self) -> SetupConfidence:
        return self.confidence_reference

    @property
    def market_regime(self) -> str:
        return self.confidence_reference.market_regime

    @property
    def confidence_band(self) -> ConfidenceQualityState:
        return self.confidence_reference.quality_state

    @property
    def p_long_core(self) -> float:
        return self.directional_prediction.p_long_core

    @property
    def p_short_core(self) -> float:
        return self.directional_prediction.p_short_core

    @property
    def directional_edge(self) -> float:
        return self.directional_prediction.directional_edge

    @property
    def directional_strength(self) -> float:
        return self.directional_prediction.directional_strength

    def to_dict(self) -> dict[str, object]:
        return {
            "prediction_id": self.prediction_id,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "directional_prediction": self.directional_prediction.to_dict(),
            "confidence_reference": self.confidence_reference.to_dict(),
            "p_long": self.p_long,
            "p_short": self.p_short,
            "edge": self.edge,
            "direction": self.direction.value,
            "setup_confidence": self.setup_confidence,
            "confidence_band": self.confidence_band.value,
            "opportunity_quality": self.opportunity_quality,
            "model_signal": self.model_signal.value,
            "opportunity_state": self.opportunity_state.value,
            "eligibility_reason": self.eligibility_reason,
            "fusion_state": self.fusion_state.value,
            "opportunity_quality_state": self.opportunity_quality_state.value,
            "market_regime": self.market_regime,
            "provenance": self.provenance.to_dict(),
            "evidence": self.evidence.to_dict() if self.evidence is not None else None,
        }

    def to_json(self) -> str:
        """Return canonical JSON suitable for deterministic audit records."""
        return _json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FusedPrediction":
        timestamp = data["timestamp_utc"] if "timestamp_utc" in data else data["timestamp"]
        directional_data = (
            data["directional_prediction"]
            if "directional_prediction" in data
            else data["directional_prediction_reference"]
        )
        confidence_data = (
            data["confidence_reference"]
            if "confidence_reference" in data
            else data["setup_confidence_reference"]
        )
        confidence_reference = SetupConfidence.from_dict(confidence_data)
        provenance = FusionProvenance.from_dict(data.get("provenance", {}))
        direction = _directional_side(data["direction"])
        opportunity_state = OpportunityState(
            str(
                data.get(
                    "opportunity_state",
                    _opportunity_state(direction, confidence_reference.quality_state).value,
                )
            )
        )
        return cls(
            str(data["prediction_id"]),
            datetime.fromisoformat(str(timestamp)),
            DirectionalPrediction.from_dict(directional_data),
            confidence_reference,
            float(data["p_long"]),
            float(data["p_short"]),
            float(data["edge"]),
            direction,
            float(data["setup_confidence"]),
            float(data["opportunity_quality"]),
            _decision_side(data["model_signal"]),
            FusionState(str(data.get("fusion_state", FusionState.CONFIDENCE_NEUTRAL.value))),
            OpportunityQualityState(
                str(data.get("opportunity_quality_state", OpportunityQualityState.FAIR.value))
            ),
            provenance,
            FusionEvidence.from_dict(data["evidence"]) if data.get("evidence") else None,
            opportunity_state,
            str(
                data.get(
                    "eligibility_reason",
                    _eligibility_reason(opportunity_state),
                )
            ),
        )


def fuse_predictions(
    directional_prediction: DirectionalPrediction,
    confidence_reference: SetupConfidence,
) -> FusedPrediction:
    """Fuse direction and setup quality without changing directional values."""
    _validate_fusion_inputs(directional_prediction, confidence_reference)
    opportunity_state = _opportunity_state(
        directional_prediction.direction, confidence_reference.quality_state
    )
    return FusedPrediction(
        prediction_id=directional_prediction.prediction_id,
        timestamp_utc=directional_prediction.timestamp_utc,
        directional_prediction=directional_prediction,
        confidence_reference=confidence_reference,
        p_long=directional_prediction.p_long_core,
        p_short=directional_prediction.p_short_core,
        edge=directional_prediction.directional_edge,
        direction=directional_prediction.direction,
        setup_confidence=confidence_reference.confidence,
        opportunity_quality=confidence_reference.opportunity_quality,
        model_signal=_model_signal(directional_prediction.direction, opportunity_state),
        fusion_state=_fusion_state(
            directional_prediction.direction, confidence_reference.confidence
        ),
        opportunity_quality_state=_opportunity_quality_state(confidence_reference.confidence),
        provenance=FusionProvenance(
            directional_model_id=directional_prediction.model_id,
            confidence_model_id=confidence_reference.model_id,
        ),
        opportunity_state=opportunity_state,
        eligibility_reason=_eligibility_reason(opportunity_state),
    )


def fuse_predictions_legacy(
    directional_prediction: DirectionalPrediction,
    confidence_reference: SetupConfidence,
) -> FusedPrediction:
    """Read-only compatibility path for the earlier probability-warping V2."""
    _validate_fusion_inputs(directional_prediction, confidence_reference)
    confidence = confidence_reference.confidence
    if directional_prediction.direction is DirectionalSide.UNCERTAIN:
        p_long = p_short = 0.5
    else:
        scale = 0.5 + confidence
        p_long = _bounded_probability(0.5 + (directional_prediction.p_long_core - 0.5) * scale)
        p_short = _bounded_probability(0.5 + (directional_prediction.p_short_core - 0.5) * scale)
    return FusedPrediction(
        prediction_id=directional_prediction.prediction_id,
        timestamp_utc=directional_prediction.timestamp_utc,
        directional_prediction=directional_prediction,
        confidence_reference=confidence_reference,
        p_long=p_long,
        p_short=p_short,
        edge=p_long - p_short,
        direction=directional_prediction.direction,
        setup_confidence=confidence_reference.confidence,
        opportunity_quality=confidence_reference.opportunity_quality,
        model_signal=_legacy_model_signal(directional_prediction.direction),
        fusion_state=_fusion_state(directional_prediction.direction, confidence),
        opportunity_quality_state=_opportunity_quality_state(confidence),
        provenance=FusionProvenance(
            directional_model_id=directional_prediction.model_id,
            confidence_model_id=confidence_reference.model_id,
            fusion_schema_version=LEGACY_FUSION_SCHEMA_VERSION,
            formula=LEGACY_FUSION_FORMULA,
        ),
        opportunity_state=_opportunity_state(
            directional_prediction.direction, confidence_reference.quality_state
        ),
        eligibility_reason=_eligibility_reason(
            _opportunity_state(directional_prediction.direction, confidence_reference.quality_state)
        ),
    )


def _validate_fusion_inputs(
    directional_prediction: DirectionalPrediction,
    confidence_reference: SetupConfidence,
) -> None:
    if not isinstance(directional_prediction, DirectionalPrediction):
        raise TypeError("fusion requires a DirectionalPrediction")
    if not isinstance(confidence_reference, SetupConfidence):
        raise TypeError("fusion requires a SetupConfidence")
    if directional_prediction.prediction_id != confidence_reference.prediction_id:
        raise ValueError("directional and confidence prediction ids must match")
    if directional_prediction.timestamp_utc != confidence_reference.timestamp_utc:
        raise ValueError("directional and confidence timestamps must match")


fuse_opportunity_predictions = fuse_predictions


def _bounded_probability(value: float) -> float:
    return min(1.0, max(0.0, value))


def _fusion_state(direction: DirectionalSide, confidence: float) -> FusionState:
    if direction is DirectionalSide.UNCERTAIN:
        return FusionState.UNCERTAIN_DIRECTION
    if confidence < 1 / 3:
        return FusionState.LOW_CONFIDENCE
    if confidence >= 2 / 3:
        return FusionState.CONFIDENCE_SUPPORTED
    return FusionState.CONFIDENCE_NEUTRAL


def _opportunity_quality_state(confidence: float) -> OpportunityQualityState:
    if confidence < 1 / 3:
        return OpportunityQualityState.POOR
    if confidence < 0.5:
        return OpportunityQualityState.FAIR
    if confidence < 2 / 3:
        return OpportunityQualityState.GOOD
    return OpportunityQualityState.STRONG


def _opportunity_state(
    direction: DirectionalSide, confidence_band: ConfidenceQualityState
) -> OpportunityState:
    if direction is DirectionalSide.UNCERTAIN:
        return OpportunityState.NO_DIRECTION
    if confidence_band is ConfidenceQualityState.LOW:
        return OpportunityState.LOW_QUALITY
    if confidence_band is ConfidenceQualityState.HIGH:
        return OpportunityState.HIGH_QUALITY
    return OpportunityState.ELIGIBLE


def _confidence_quality_state(value: float) -> ConfidenceQualityState:
    if value < 1 / 3:
        return ConfidenceQualityState.LOW
    if value >= 2 / 3:
        return ConfidenceQualityState.HIGH
    return ConfidenceQualityState.MEDIUM


def _model_signal(direction: DirectionalSide, opportunity_state: OpportunityState) -> DecisionSide:
    if opportunity_state in (OpportunityState.NO_DIRECTION, OpportunityState.LOW_QUALITY):
        return DecisionSide.NONE
    return DecisionSide(direction.value)


def _legacy_model_signal(direction: DirectionalSide) -> DecisionSide:
    return (
        DecisionSide.NONE
        if direction is DirectionalSide.UNCERTAIN
        else DecisionSide(direction.value)
    )


def _eligibility_reason(opportunity_state: OpportunityState) -> str:
    return {
        OpportunityState.NO_DIRECTION: "no_directional_edge",
        OpportunityState.LOW_QUALITY: "low_setup_quality",
        OpportunityState.ELIGIBLE: "medium_setup_quality",
        OpportunityState.HIGH_QUALITY: "high_setup_quality",
    }[opportunity_state]


def _grouped_drivers(
    drivers: tuple[FeatureDriver, ...],
    *,
    directional: bool,
) -> tuple[GroupedContribution, ...]:
    grouped: dict[ExplanationFeatureGroup, list[FeatureDriver]] = {}
    for driver in drivers:
        group = (
            _directional_driver_group(driver.feature_name)
            if directional
            else _confidence_driver_group(driver.feature_name)
        )
        grouped.setdefault(group, []).append(driver)
    output: list[GroupedContribution] = []
    total_absolute = sum(
        abs(float(driver.contribution))
        for values in grouped.values()
        for driver in values
        if driver.contribution is not None
    )
    for group, values in sorted(grouped.items(), key=lambda item: item[0].value):
        contributions = tuple(
            ExplanationContribution(
                driver.feature_name,
                driver.contribution,
                abs(driver.contribution) if driver.contribution is not None else None,
                group,
            )
            for driver in values
            if driver.contribution is not None
        )
        signed = sum(float(item.contribution or 0.0) for item in contributions)
        magnitude = sum(float(item.magnitude or 0.0) for item in contributions)
        output.append(
            GroupedContribution(
                semantic_group=group,
                signed_contribution=signed,
                absolute_magnitude=magnitude,
                share_of_total_absolute=magnitude / total_absolute if total_absolute else 0.0,
                dominant_features=contributions,
            )
        )
    return tuple(output)


def _directional_driver_group(name: str) -> ExplanationFeatureGroup:
    if name in {"return_1", "return_5", "momentum_5_norm", "price_velocity_1_norm"}:
        return ExplanationFeatureGroup.MOMENTUM
    if name in {"price_to_vwap_norm", "vwap_slope_norm"}:
        return ExplanationFeatureGroup.VWAP
    if name in {
        "distance_to_recent_high_10_norm",
        "distance_to_recent_low_10_norm",
        "hh_hl_lh_ll",
    }:
        return ExplanationFeatureGroup.DIRECTIONAL_PRICE_STRUCTURE
    return ExplanationFeatureGroup.TREND


def _confidence_driver_group(name: str) -> ExplanationFeatureGroup:
    if name in {"volume_relative_20", "volume_acceleration_1_norm"}:
        return ExplanationFeatureGroup.VOLUME
    if name in {
        "liquidity_activity_regime",
        "relative_volume_by_time",
        "relative_tick_rate_by_time",
    }:
        return ExplanationFeatureGroup.LIQUIDITY
    if name in {"breakout_rejection", "pullback_depth_norm"}:
        return ExplanationFeatureGroup.MARKET_STRUCTURE
    if name in {
        "body_size_norm",
        "candle_range_norm",
        "upper_wick_norm",
        "lower_wick_norm",
        "body_range_ratio",
        "close_position_in_range",
        "candle_direction",
        "range_expansion",
        "consecutive_direction",
        "candle_range_vs_volatility",
        "candle_sequence_direction",
        "candle_sequence_consistency",
    }:
        return ExplanationFeatureGroup.CANDLE_STRUCTURE
    if name in {
        "spread_norm",
        "tick_rate_10",
        "tick_velocity_10",
        "up_down_balance_10",
        "tick_imbalance_10",
        "relative_spread_by_time",
    }:
        return ExplanationFeatureGroup.MICROSTRUCTURE
    if name in {
        "realized_volatility_10",
        "volatility_regime",
        "compression_expansion",
        "relative_volatility_by_time",
        "relative_range_by_time",
    }:
        return ExplanationFeatureGroup.VOLATILITY
    return ExplanationFeatureGroup.SESSION_CONTEXT


def _default_fusion_evidence(fused: FusedPrediction) -> FusionEvidence:
    directional = fused.directional_prediction
    confidence = fused.confidence_reference
    return FusionEvidence(
        directional_drivers=directional.directional_drivers,
        directional_group_contributions=_grouped_drivers(
            directional.directional_drivers, directional=True
        ),
        confidence_drivers=confidence.confidence_drivers,
        confidence_group_contributions=_grouped_drivers(
            confidence.confidence_drivers, directional=False
        ),
        pre_fusion_p_long=directional.p_long_core,
        pre_fusion_p_short=directional.p_short_core,
        post_fusion_p_long=fused.p_long,
        post_fusion_p_short=fused.p_short,
        confidence_delta_long=fused.p_long - directional.p_long_core,
        confidence_delta_short=fused.p_short - directional.p_short_core,
        final_direction=fused.direction,
    )


class DirectionalCore(Protocol):
    """Runtime boundary for direction-only inference."""

    def predict(self, features: DirectionalFeatureSet) -> DirectionalPrediction: ...


class ConfidenceContextEngine(Protocol):
    """Runtime boundary for setup quality; no directional argument exists."""

    def evaluate(self, features: ConfidenceContextFeatureSet) -> SetupConfidence: ...


class Fusion(Protocol):
    """Runtime boundary requiring both stage outputs before Strategy."""

    def fuse(
        self,
        directional_prediction: DirectionalPrediction,
        confidence_reference: SetupConfidence,
    ) -> FusedPrediction: ...


PredictionFusion = Fusion


def _directional_side(value: DirectionalSide | DecisionSide | str) -> DirectionalSide:
    """Accept the IV2-0 NONE spelling while serializing only UNCERTAIN."""
    if isinstance(value, DirectionalSide):
        return value
    if isinstance(value, DecisionSide):
        return (
            DirectionalSide.UNCERTAIN
            if value is DecisionSide.NONE
            else DirectionalSide(value.value)
        )
    return DirectionalSide.UNCERTAIN if str(value) == "NONE" else DirectionalSide(str(value))


def _decision_side(value: DecisionSide | DirectionalSide | str) -> DecisionSide:
    """Normalize legacy UNCERTAIN and current NONE model-signal spellings."""
    if isinstance(value, DecisionSide):
        return value
    if isinstance(value, DirectionalSide):
        return (
            DecisionSide.NONE if value is DirectionalSide.UNCERTAIN else DecisionSide(value.value)
        )
    return DecisionSide.NONE if str(value) == "UNCERTAIN" else DecisionSide(str(value))
