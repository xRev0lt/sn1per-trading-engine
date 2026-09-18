"""Dependency-free contracts for market observations and decisions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


class DecisionSide(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    NONE = "NONE"


@dataclass(frozen=True, slots=True)
class MarketEvent:
    timestamp_utc: datetime
    bid: float
    ask: float
    last: float
    volume: float = 0
    flags: frozenset[str] = frozenset()
    source_sequence: int | None = None
    symbol_context: str | None = None
    session_open_utc: datetime | None = None
    session_close_utc: datetime | None = None
    session_id: str | None = None
    session_source: str | None = None
    session_provenance: str | None = None
    session_quality_flags: frozenset[str] = frozenset()
    broker_session_open_utc: datetime | None = None
    broker_session_close_utc: datetime | None = None
    broker_session_id: str | None = None
    broker_session_source: str | None = None
    broker_session_provenance: str | None = None
    market_session_open_utc: datetime | None = None
    market_session_close_utc: datetime | None = None
    market_session_id: str | None = None
    market_session_source: str | None = None
    market_session_provenance: str | None = None


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    timestamp_utc: datetime
    feature_schema_version: str
    numeric_features: dict[str, float] = field(default_factory=dict)
    context_features: dict[str, str] = field(default_factory=dict)
    quality_flags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Prediction:
    timestamp_utc: datetime
    p_long: float
    p_short: float
    model_id: str
    feature_schema_version: str
    prediction_id: str | None = None
    model_version: str | None = None
    model_maturity: str | None = None
    # Optional Intelligence V2 read-through metadata.  Legacy V0/V1 callers
    # leave these fields unset and retain the original contract unchanged.
    intelligence_version: str | None = None
    directional_model_id: str | None = None
    confidence_model_id: str | None = None
    p_long_core: float | None = None
    p_short_core: float | None = None
    setup_confidence: float | None = None
    opportunity_quality: float | None = None
    confidence_band: str | None = None
    opportunity_state: str | None = None
    model_signal: DecisionSide | None = None

    def identified(self, snapshot: FeatureSnapshot) -> "Prediction":
        """Bind the existing deterministic identity before execution or fan-out."""
        return (
            self
            if self.prediction_id
            else replace(self, prediction_id=_prediction_id(snapshot, self))
        )

    @property
    def directional_edge(self) -> float:
        return self.p_long - self.p_short


@dataclass(frozen=True, slots=True)
class Decision:
    timestamp_utc: datetime
    side: DecisionSide
    confidence: float
    reason_codes: tuple[str, ...] = ()


class ExplanationFeatureGroup(StrEnum):
    TREND = "Trend"
    MOMENTUM = "Momentum"
    VWAP = "VWAP"
    DIRECTIONAL_PRICE_STRUCTURE = "Directional Price Structure"
    MARKET_STRUCTURE = "Market Structure"
    CANDLE_STRUCTURE = "Candle Structure"
    VOLATILITY = "Volatility"
    VOLUME = "Volume"
    LIQUIDITY = "Liquidity"
    MICROSTRUCTURE = "Microstructure"
    SESSION_CONTEXT = "Session Context"
    OTHER = "Other"


class SemanticDirection(StrEnum):
    SUPPORTS = "SUPPORTS"
    OPPOSES = "OPPOSES"
    NEUTRAL = "NEUTRAL"


class SemanticSignalState(StrEnum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    SUPPORTIVE = "SUPPORTIVE"
    OPPOSED = "OPPOSED"
    EXPANDING = "EXPANDING"
    CONTRACTING = "CONTRACTING"
    NEUTRAL = "NEUTRAL"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class GroupedContribution:
    semantic_group: ExplanationFeatureGroup
    signed_contribution: float
    absolute_magnitude: float
    share_of_total_absolute: float
    dominant_features: tuple[ExplanationContribution, ...] = ()
    direction: SemanticDirection = SemanticDirection.NEUTRAL

    def to_dict(self) -> dict[str, object]:
        return {
            "semantic_group": self.semantic_group.value,
            "signed_contribution": self.signed_contribution,
            "absolute_magnitude": self.absolute_magnitude,
            "share_of_total_absolute": self.share_of_total_absolute,
            "dominant_features": [item.to_dict() for item in self.dominant_features],
            "direction": self.direction.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GroupedContribution":
        return cls(
            ExplanationFeatureGroup(str(data["semantic_group"])),
            float(data.get("signed_contribution", 0.0)),
            float(data.get("absolute_magnitude", 0.0)),
            float(data.get("share_of_total_absolute", 0.0)),
            tuple(
                ExplanationContribution.from_dict(item)
                for item in data.get("dominant_features", ())
            ),
            SemanticDirection(str(data.get("direction", SemanticDirection.NEUTRAL.value))),
        )


@dataclass(frozen=True, slots=True)
class SemanticSignal:
    name: str
    state: SemanticSignalState
    strength: float | None
    source_features: tuple[str, ...]
    long_contribution: float | None
    short_contribution: float | None
    confidence: float | None
    coverage: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "state": self.state.value,
            "strength": self.strength,
            "source_features": list(self.source_features),
            "long_contribution": self.long_contribution,
            "short_contribution": self.short_contribution,
            "confidence": self.confidence,
            "coverage": self.coverage,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticSignal":
        return cls(
            str(data["name"]),
            SemanticSignalState(str(data.get("state", SemanticSignalState.UNAVAILABLE.value))),
            _optional_float(data.get("strength")),
            tuple(str(item) for item in data.get("source_features", ())),
            _optional_float(data.get("long_contribution")),
            _optional_float(data.get("short_contribution")),
            _optional_float(data.get("confidence")),
            _optional_float(data.get("coverage")),
        )


class SemanticGraphNodeType(StrEnum):
    INPUT_FEATURE = "INPUT_FEATURE"
    SEMANTIC_GROUP = "SEMANTIC_GROUP"
    CONTRIBUTION = "CONTRIBUTION"
    OUTPUT = "OUTPUT"


@dataclass(frozen=True, slots=True)
class SemanticGraphNode:
    node_id: str
    node_type: SemanticGraphNodeType
    label: str
    semantic_group: ExplanationFeatureGroup | None = None
    side: DecisionSide | None = None
    value: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "label": self.label,
            "semantic_group": self.semantic_group.value if self.semantic_group else None,
            "side": self.side.value if self.side else None,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticGraphNode":
        group = data.get("semantic_group")
        side = data.get("side")
        return cls(
            str(data["node_id"]),
            SemanticGraphNodeType(str(data["node_type"])),
            str(data["label"]),
            ExplanationFeatureGroup(str(group)) if group else None,
            DecisionSide(str(side)) if side else None,
            _optional_float(data.get("value")),
        )


@dataclass(frozen=True, slots=True)
class SemanticGraphEdge:
    edge_id: str
    source: str
    target: str
    relation: str
    value: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "edge_id": self.edge_id,
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticGraphEdge":
        return cls(
            str(data["edge_id"]),
            str(data["source"]),
            str(data["target"]),
            str(data["relation"]),
            _optional_float(data.get("value")),
        )


@dataclass(frozen=True, slots=True)
class ExplanationFeature:
    name: str
    raw_value: float | None
    transformed_value: float | None
    semantic_group: ExplanationFeatureGroup

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "raw_value": self.raw_value,
            "transformed_value": self.transformed_value,
            "semantic_group": self.semantic_group.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExplanationFeature":
        return cls(
            str(data["name"]),
            _optional_float(data.get("raw_value")),
            _optional_float(data.get("transformed_value")),
            ExplanationFeatureGroup(str(data["semantic_group"])),
        )


@dataclass(frozen=True, slots=True)
class ExplanationContribution:
    feature_name: str
    contribution: float | None
    magnitude: float | None
    semantic_group: ExplanationFeatureGroup

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "contribution": self.contribution,
            "magnitude": self.magnitude,
            "semantic_group": self.semantic_group.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExplanationContribution":
        return cls(
            str(data["feature_name"]),
            _optional_float(data.get("contribution")),
            _optional_float(data.get("magnitude")),
            ExplanationFeatureGroup(str(data["semantic_group"])),
        )


@dataclass(frozen=True, slots=True)
class ExplanationChannel:
    """One model-side explanation; None means unavailable, never fabricated."""

    base_contribution: float | None = None
    contributions: tuple[ExplanationContribution, ...] = ()
    top_positive_drivers: tuple[ExplanationContribution, ...] = ()
    top_negative_drivers: tuple[ExplanationContribution, ...] = ()
    contribution_space: str = "log_odds"
    raw_margin: float | None = None
    reconstructed_raw_margin: float | None = None
    probability: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "base_contribution": self.base_contribution,
            "contributions": [item.to_dict() for item in self.contributions],
            "top_positive_drivers": [item.to_dict() for item in self.top_positive_drivers],
            "top_negative_drivers": [item.to_dict() for item in self.top_negative_drivers],
            "contribution_space": self.contribution_space,
            "raw_margin": self.raw_margin,
            "reconstructed_raw_margin": self.reconstructed_raw_margin,
            "probability": self.probability,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExplanationChannel":
        def items(key: str) -> tuple[ExplanationContribution, ...]:
            return tuple(ExplanationContribution.from_dict(item) for item in data.get(key, ()))

        return cls(
            _optional_float(data.get("base_contribution")),
            items("contributions"),
            items("top_positive_drivers"),
            items("top_negative_drivers"),
            str(data.get("contribution_space", "log_odds")),
            _optional_float(data.get("raw_margin")),
            _optional_float(data.get("reconstructed_raw_margin")),
            _optional_float(data.get("probability")),
        )


@dataclass(frozen=True, slots=True)
class ExplanationSnapshot:
    """Self-contained, append-only explanation record for one prediction."""

    timestamp_utc: datetime
    prediction_id: str
    model_id: str
    feature_schema: str
    p_long: float
    p_short: float
    directional_edge: float
    final_decision: DecisionSide
    features: tuple[ExplanationFeature, ...]
    market_context: dict[str, str | float | None] = field(default_factory=dict)
    model_version: str | None = None
    model_maturity: str | None = None
    long_explanation: ExplanationChannel | None = None
    short_explanation: ExplanationChannel | None = None
    grouped_long_contributions: tuple[GroupedContribution, ...] | None = None
    grouped_short_contributions: tuple[GroupedContribution, ...] | None = None
    semantic_signals: tuple[SemanticSignal, ...] = ()
    graph_nodes: tuple[SemanticGraphNode, ...] = ()
    graph_edges: tuple[SemanticGraphEdge, ...] = ()
    intelligence_v2: dict[str, object] | None = None
    schema_version: str = "explanation-v0"

    @classmethod
    def from_prediction(
        cls,
        snapshot: FeatureSnapshot,
        prediction: Prediction,
        decision: Decision,
        *,
        model_version: str | None = None,
        model_maturity: str | None = None,
        long_explanation: ExplanationChannel | None = None,
        short_explanation: ExplanationChannel | None = None,
        intelligence_v2: dict[str, object] | None = None,
    ) -> "ExplanationSnapshot":
        prediction_id = prediction.prediction_id or _prediction_id(snapshot, prediction)
        grouped_long = aggregate_explanation_channel(long_explanation)
        grouped_short = aggregate_explanation_channel(short_explanation)
        graph_nodes, graph_edges = build_semantic_graph(
            snapshot, long_explanation, short_explanation
        )
        return cls(
            timestamp_utc=prediction.timestamp_utc,
            prediction_id=prediction_id,
            model_id=prediction.model_id,
            feature_schema=snapshot.feature_schema_version,
            p_long=prediction.p_long,
            p_short=prediction.p_short,
            directional_edge=prediction.directional_edge,
            final_decision=decision.side,
            features=_explanation_features(snapshot),
            market_context=_market_context(snapshot),
            model_version=model_version or prediction.model_version,
            model_maturity=model_maturity or prediction.model_maturity,
            long_explanation=long_explanation,
            short_explanation=short_explanation,
            grouped_long_contributions=grouped_long,
            grouped_short_contributions=grouped_short,
            semantic_signals=build_semantic_signals(snapshot, grouped_long, grouped_short),
            graph_nodes=graph_nodes,
            graph_edges=graph_edges,
            intelligence_v2=dict(intelligence_v2) if intelligence_v2 is not None else None,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "prediction_id": self.prediction_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "model_maturity": self.model_maturity,
            "feature_schema": self.feature_schema,
            "p_long": self.p_long,
            "p_short": self.p_short,
            "directional_edge": self.directional_edge,
            "final_decision": self.final_decision.value,
            "features": [item.to_dict() for item in self.features],
            "market_context": dict(sorted(self.market_context.items())),
            "long_explanation": (
                self.long_explanation.to_dict() if self.long_explanation is not None else None
            ),
            "short_explanation": (
                self.short_explanation.to_dict() if self.short_explanation is not None else None
            ),
            "grouped_long_contributions": (
                [item.to_dict() for item in self.grouped_long_contributions]
                if self.grouped_long_contributions is not None
                else None
            ),
            "grouped_short_contributions": (
                [item.to_dict() for item in self.grouped_short_contributions]
                if self.grouped_short_contributions is not None
                else None
            ),
            "semantic_signals": [item.to_dict() for item in self.semantic_signals],
            "graph_nodes": [item.to_dict() for item in self.graph_nodes],
            "graph_edges": [item.to_dict() for item in self.graph_edges],
            "intelligence_v2": self.intelligence_v2,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExplanationSnapshot":
        return cls(
            timestamp_utc=datetime.fromisoformat(str(data["timestamp_utc"])),
            prediction_id=str(data["prediction_id"]),
            model_id=str(data["model_id"]),
            feature_schema=str(data.get("feature_schema", data.get("feature_schema_version", ""))),
            p_long=float(data["p_long"]),
            p_short=float(data["p_short"]),
            directional_edge=float(
                data.get("directional_edge", float(data["p_long"]) - float(data["p_short"]))
            ),
            final_decision=DecisionSide(str(data.get("final_decision", data.get("side", "NONE")))),
            features=tuple(ExplanationFeature.from_dict(item) for item in data.get("features", ())),
            market_context=dict(data.get("market_context", {})),
            model_version=data.get("model_version"),
            model_maturity=data.get("model_maturity"),
            long_explanation=(
                ExplanationChannel.from_dict(data["long_explanation"])
                if data.get("long_explanation") is not None
                else None
            ),
            short_explanation=(
                ExplanationChannel.from_dict(data["short_explanation"])
                if data.get("short_explanation") is not None
                else None
            ),
            grouped_long_contributions=(
                tuple(
                    GroupedContribution.from_dict(item)
                    for item in data["grouped_long_contributions"]
                )
                if data.get("grouped_long_contributions") is not None
                else None
            ),
            grouped_short_contributions=(
                tuple(
                    GroupedContribution.from_dict(item)
                    for item in data["grouped_short_contributions"]
                )
                if data.get("grouped_short_contributions") is not None
                else None
            ),
            semantic_signals=tuple(
                SemanticSignal.from_dict(item) for item in data.get("semantic_signals", ())
            ),
            graph_nodes=tuple(
                SemanticGraphNode.from_dict(item) for item in data.get("graph_nodes", ())
            ),
            graph_edges=tuple(
                SemanticGraphEdge.from_dict(item) for item in data.get("graph_edges", ())
            ),
            intelligence_v2=(
                dict(data["intelligence_v2"])
                if isinstance(data.get("intelligence_v2"), dict)
                else None
            ),
            schema_version=str(data.get("schema_version", "explanation-v0")),
        )


@dataclass(frozen=True, slots=True)
class LiveDecisionCycle:
    """Immutable authoritative cycle; an explanation may arrive later under the same identity."""

    cycle_sequence: int
    cycle_id: str
    prediction_id: str
    market_event_timestamp_utc: datetime
    prediction_timestamp_utc: datetime
    p_long: float
    p_short: float
    directional_edge: float
    explanation: ExplanationSnapshot | None
    model_signal: DecisionSide
    final_action: str
    strategy_eligible: bool
    threshold_evidence: tuple[str, ...] = ()
    lifecycle_state: dict[str, Any] | None = None
    block_reason: str | None = None
    execution_attempted: bool = False
    execution_status: str | None = None
    execution_reason: str | None = None
    execution_retcode: int | None = None
    order_id: int | None = None
    deal_id: int | None = None
    execution_timestamp_utc: datetime | None = None
    submission_timestamp_utc: datetime | None = None

    model_id: str | None = None
    feature_schema: str | None = None
    model_maturity: str | None = None
    decision_timestamp_utc: datetime | None = None
    cooldown_started_utc: datetime | None = None
    cooldown_duration_ms: float | None = None
    cooldown_remaining_ms: float | None = None
    execution_state: str | None = None
    execution_id: str | None = None
    execution_mode: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "market_event_timestamp_utc",
            "prediction_timestamp_utc",
            "execution_timestamp_utc",
            "submission_timestamp_utc",
            "decision_timestamp_utc",
            "cooldown_started_utc",
        ):
            value = getattr(self, name)
            if value is not None:
                if value.tzinfo is None:
                    raise ValueError(f"{name} must be timezone-aware")
                object.__setattr__(self, name, value.astimezone(timezone.utc))
        if self.decision_timestamp_utc is None:
            object.__setattr__(self, "decision_timestamp_utc", self.prediction_timestamp_utc)
        if self.cooldown_duration_ms is not None and self.cooldown_duration_ms < 0:
            raise ValueError("cycle cooldown duration must not be negative")
        if self.cooldown_remaining_ms is not None and self.cooldown_remaining_ms < 0:
            raise ValueError("cycle cooldown remaining must not be negative")
        if self.cycle_sequence < 1:
            raise ValueError("cycle sequence must be positive")
        if not (0 <= self.p_long <= 1 and 0 <= self.p_short <= 1):
            raise ValueError("cycle probabilities must be finite and between zero and one")
        if not (-1 <= self.directional_edge <= 1):
            raise ValueError("cycle edge must be finite and between minus one and one")
        if self.explanation is None:
            if not self.model_id or not self.feature_schema:
                raise ValueError("a core cycle requires model and feature identity")
            return
        for name in ("model_id", "feature_schema", "model_maturity"):
            supplied = getattr(self, name)
            value = getattr(self.explanation, name)
            if supplied is not None and supplied != value:
                raise ValueError("cycle and explanation model metadata must match")
            object.__setattr__(self, name, value)
        if self.explanation.prediction_id != self.prediction_id:
            raise ValueError("cycle and explanation prediction ids must match")
        if self.explanation.timestamp_utc != self.prediction_timestamp_utc:
            raise ValueError("cycle and explanation timestamps must match")
        if self.explanation.p_long != self.p_long or self.explanation.p_short != self.p_short:
            raise ValueError("cycle probabilities must match the explanation")
        if self.explanation.directional_edge != self.directional_edge:
            raise ValueError("cycle edge must match the explanation")

    def to_dict(self, *, include_explanation: bool = True) -> dict[str, object]:
        return {
            "cycle_sequence": self.cycle_sequence,
            "cycle_id": self.cycle_id,
            "prediction_id": self.prediction_id,
            "market_event_timestamp_utc": self.market_event_timestamp_utc.isoformat(),
            "prediction_timestamp_utc": self.prediction_timestamp_utc.isoformat(),
            "p_long": self.p_long,
            "p_short": self.p_short,
            "directional_edge": self.directional_edge,
            "explanation": self.explanation.to_dict()
            if include_explanation and self.explanation
            else None,
            "model_id": self.model_id,
            "feature_schema": self.feature_schema,
            "model_maturity": self.model_maturity,
            "decision_timestamp_utc": self.decision_timestamp_utc.isoformat()
            if self.decision_timestamp_utc is not None
            else None,
            "cooldown_started_utc": self.cooldown_started_utc.isoformat()
            if self.cooldown_started_utc is not None
            else None,
            "cooldown_duration_ms": self.cooldown_duration_ms,
            "cooldown_remaining_ms": self.cooldown_remaining_ms,
            "execution_state": self.execution_state,
            "execution_id": self.execution_id,
            "execution_mode": self.execution_mode,
            "model_signal": self.model_signal.value,
            "final_action": self.final_action,
            "strategy_eligible": self.strategy_eligible,
            "threshold_evidence": list(self.threshold_evidence),
            "lifecycle_state": self.lifecycle_state,
            "block_reason": self.block_reason,
            "execution_attempted": self.execution_attempted,
            "execution_status": self.execution_status,
            "execution_reason": self.execution_reason,
            "execution_retcode": self.execution_retcode,
            "order_id": self.order_id,
            "deal_id": self.deal_id,
            "execution_timestamp_utc": (
                self.execution_timestamp_utc.isoformat()
                if self.execution_timestamp_utc is not None
                else None
            ),
            "submission_timestamp_utc": (
                self.submission_timestamp_utc.isoformat()
                if self.submission_timestamp_utc is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LiveDecisionCycle":
        explanation = (
            ExplanationSnapshot.from_dict(data["explanation"])
            if isinstance(data.get("explanation"), dict)
            else None
        )
        default_signal = explanation.final_decision.value if explanation else "NONE"
        return cls(
            int(data["cycle_sequence"]),
            str(data["cycle_id"]),
            str(data["prediction_id"]),
            datetime.fromisoformat(str(data["market_event_timestamp_utc"])),
            datetime.fromisoformat(str(data["prediction_timestamp_utc"])),
            float(data["p_long"]),
            float(data["p_short"]),
            float(data["directional_edge"]),
            explanation,
            DecisionSide(str(data.get("model_signal", default_signal))),
            str(data.get("final_action", default_signal)),
            bool(data.get("strategy_eligible", False)),
            tuple(str(item) for item in data.get("threshold_evidence", ())),
            (
                dict(data["lifecycle_state"])
                if isinstance(data.get("lifecycle_state"), dict)
                else None
            ),
            str(data["block_reason"]) if data.get("block_reason") is not None else None,
            bool(data.get("execution_attempted", False)),
            str(data["execution_status"]) if data.get("execution_status") is not None else None,
            str(data["execution_reason"]) if data.get("execution_reason") is not None else None,
            int(data["execution_retcode"]) if data.get("execution_retcode") is not None else None,
            int(data["order_id"]) if data.get("order_id") is not None else None,
            int(data["deal_id"]) if data.get("deal_id") is not None else None,
            (
                datetime.fromisoformat(str(data["execution_timestamp_utc"]))
                if data.get("execution_timestamp_utc") is not None
                else None
            ),
            (
                datetime.fromisoformat(str(data["submission_timestamp_utc"]))
                if data.get("submission_timestamp_utc") is not None
                else None
            ),
            model_id=data.get("model_id"),
            feature_schema=data.get("feature_schema"),
            model_maturity=data.get("model_maturity"),
            decision_timestamp_utc=(
                datetime.fromisoformat(str(data["decision_timestamp_utc"]))
                if data.get("decision_timestamp_utc") is not None
                else None
            ),
            cooldown_started_utc=(
                datetime.fromisoformat(str(data["cooldown_started_utc"]))
                if data.get("cooldown_started_utc") is not None
                else None
            ),
            cooldown_duration_ms=(
                float(data["cooldown_duration_ms"])
                if data.get("cooldown_duration_ms") is not None
                else None
            ),
            cooldown_remaining_ms=(
                float(data["cooldown_remaining_ms"])
                if data.get("cooldown_remaining_ms") is not None
                else None
            ),
            execution_state=(
                str(data["execution_state"]) if data.get("execution_state") is not None else None
            ),
            execution_id=(
                str(data["execution_id"]) if data.get("execution_id") is not None else None
            ),
            execution_mode=(
                str(data["execution_mode"]) if data.get("execution_mode") is not None else None
            ),
        )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _names(*items: str) -> tuple[str, ...]:
    return items


_FEATURE_GROUPS: dict[str, ExplanationFeatureGroup] = {
    name: group
    for group, names in (
        (
            ExplanationFeatureGroup.MOMENTUM,
            _names(
                "return_1",
                "return_5",
                "momentum_5",
                "momentum_5_norm",
                "price_velocity_1",
                "price_velocity_1_norm",
            ),
        ),
        (
            ExplanationFeatureGroup.VWAP,
            _names(
                "session_vwap",
                "price_to_vwap",
                "price_to_vwap_norm",
                "vwap_slope_5",
                "vwap_slope_norm",
            ),
        ),
        (
            ExplanationFeatureGroup.CANDLE_STRUCTURE,
            _names(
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
            ),
        ),
        (
            ExplanationFeatureGroup.VOLATILITY,
            _names(
                "realized_volatility_10",
                "recent_range_10",
                "volatility_regime",
                "compression_expansion",
                "relative_volatility_by_time",
                "relative_range_by_time",
            ),
        ),
        (
            ExplanationFeatureGroup.LIQUIDITY,
            _names(
                "volume_current",
                "volume_relative_20",
                "volume_acceleration_1",
                "volume_acceleration_1_norm",
                "liquidity_activity_regime",
                "relative_volume_by_time",
                "relative_tick_rate_by_time",
            ),
        ),
        (
            ExplanationFeatureGroup.MICROSTRUCTURE,
            _names(
                "spread",
                "spread_norm",
                "tick_rate_10",
                "tick_velocity_10",
                "up_down_balance_10",
                "tick_imbalance_10",
                "relative_spread_by_time",
            ),
        ),
        (
            ExplanationFeatureGroup.SESSION_CONTEXT,
            _names(
                "minutes_since_session_open",
                "minutes_to_session_close",
                "normalized_session_progress",
                "session_progress_sin",
                "session_progress_cos",
            ),
        ),
        (
            ExplanationFeatureGroup.TREND,
            _names(
                "ema_9",
                "ema_20",
                "ema_50",
                "ema_9_distance",
                "ema_20_distance",
                "ema_50_distance",
                "price_to_ema_9_norm",
                "price_to_ema_20_norm",
                "price_to_ema_50_norm",
                "ema_9_20_spread",
                "ema_20_50_spread",
                "ema_9_20_spread_norm",
                "ema_20_50_spread_norm",
                "ema_9_slope",
                "ema_20_slope",
                "ema_50_slope",
                "ema_9_slope_norm",
                "ema_20_slope_norm",
                "ema_50_slope_norm",
                "ema_ordering",
                "trend_persistence_10",
                "trend_strength",
                "distance_to_recent_high_10",
                "distance_to_recent_low_10",
                "distance_to_recent_high_10_norm",
                "distance_to_recent_low_10_norm",
            ),
        ),
    )
    for name in names
}


def explanation_feature_group(name: str) -> ExplanationFeatureGroup:
    """Return the stable semantic group used by explanation records."""
    return _FEATURE_GROUPS.get(name, ExplanationFeatureGroup.OTHER)


_SEMANTIC_GROUP_ORDER = (
    ExplanationFeatureGroup.TREND,
    ExplanationFeatureGroup.MOMENTUM,
    ExplanationFeatureGroup.VWAP,
    ExplanationFeatureGroup.DIRECTIONAL_PRICE_STRUCTURE,
    ExplanationFeatureGroup.MARKET_STRUCTURE,
    ExplanationFeatureGroup.CANDLE_STRUCTURE,
    ExplanationFeatureGroup.VOLATILITY,
    ExplanationFeatureGroup.VOLUME,
    ExplanationFeatureGroup.LIQUIDITY,
    ExplanationFeatureGroup.MICROSTRUCTURE,
    ExplanationFeatureGroup.SESSION_CONTEXT,
    ExplanationFeatureGroup.OTHER,
)


def aggregate_explanation_channel(
    channel: ExplanationChannel | None, *, dominant_limit: int = 3
) -> tuple[GroupedContribution, ...] | None:
    """Aggregate one side without combining it with the other side."""
    if channel is None:
        return None
    by_group: dict[ExplanationFeatureGroup, list[ExplanationContribution]] = {
        group: [] for group in _SEMANTIC_GROUP_ORDER
    }
    for item in channel.contributions:
        if item.contribution is not None:
            by_group.setdefault(item.semantic_group, []).append(item)
    total = sum(
        abs(float(item.contribution))
        for items in by_group.values()
        for item in items
        if item.contribution is not None
    )
    output = []
    for group in _SEMANTIC_GROUP_ORDER:
        items = by_group[group]
        signed = sum(float(item.contribution) for item in items if item.contribution is not None)
        magnitude = sum(
            abs(float(item.contribution)) for item in items if item.contribution is not None
        )
        direction = (
            SemanticDirection.SUPPORTS
            if signed > 1e-12
            else SemanticDirection.OPPOSES
            if signed < -1e-12
            else SemanticDirection.NEUTRAL
        )
        output.append(
            GroupedContribution(
                group,
                signed,
                magnitude,
                magnitude / total if total else 0.0,
                tuple(
                    sorted(
                        items,
                        key=lambda item: (-float(item.magnitude or 0.0), item.feature_name),
                    )[:dominant_limit]
                ),
                direction,
            )
        )
    return tuple(output)


def build_semantic_signals(
    snapshot: FeatureSnapshot,
    long_groups: tuple[GroupedContribution, ...] | None,
    short_groups: tuple[GroupedContribution, ...] | None,
) -> tuple[SemanticSignal, ...]:
    """Build display-only labels from causal feature values and side contributions."""
    features: dict[str, float | str] = {
        **snapshot.numeric_features,
        **snapshot.context_features,
    }
    definitions = (
        ("Trend strength", ("trend_strength", "ema_ordering"), ExplanationFeatureGroup.TREND),
        (
            "Momentum pressure",
            ("momentum_5_norm", "return_5", "return_1"),
            ExplanationFeatureGroup.MOMENTUM,
        ),
        ("VWAP pressure", ("price_to_vwap_norm", "price_to_vwap"), ExplanationFeatureGroup.VWAP),
        (
            "Reversal pressure",
            ("breakout_rejection", "pullback_depth_norm"),
            ExplanationFeatureGroup.CANDLE_STRUCTURE,
        ),
        (
            "Candle structure",
            ("candle_sequence_direction", "candle_direction"),
            ExplanationFeatureGroup.CANDLE_STRUCTURE,
        ),
        (
            "Volatility state",
            ("compression_expansion", "volatility_regime", "realized_volatility_10"),
            ExplanationFeatureGroup.VOLATILITY,
        ),
        (
            "Liquidity quality",
            ("liquidity_activity_regime", "relative_volume_by_time", "volume_relative_20"),
            ExplanationFeatureGroup.LIQUIDITY,
        ),
        (
            "Microstructure pressure",
            ("tick_imbalance_10", "up_down_balance_10"),
            ExplanationFeatureGroup.MICROSTRUCTURE,
        ),
        (
            "Session context",
            ("normalized_session_progress", "minutes_since_session_open"),
            ExplanationFeatureGroup.SESSION_CONTEXT,
        ),
    )
    return tuple(
        _semantic_signal(name, names, group, features, long_groups, short_groups)
        for name, names, group in definitions
    )


def _semantic_signal(
    name: str,
    source_names: tuple[str, ...],
    group: ExplanationFeatureGroup,
    features: dict[str, float | str],
    long_groups: tuple[GroupedContribution, ...] | None,
    short_groups: tuple[GroupedContribution, ...] | None,
) -> SemanticSignal:
    available = tuple(feature for feature in source_names if feature in features)
    coverage = len(available) / len(source_names)
    source_value = features[available[0]] if available else None
    if source_value is None:
        state = SemanticSignalState.UNAVAILABLE
        strength = None
    else:
        if isinstance(source_value, str):
            normalized = source_value.upper()
            strength = 1.0
            state = (
                SemanticSignalState.SUPPORTIVE
                if normalized in {"ACTIVE", "HIGH", "GOOD", "LIQUID"}
                else SemanticSignalState.OPPOSED
                if normalized in {"INACTIVE", "LOW", "POOR", "THIN"}
                else SemanticSignalState.NEUTRAL
            )
        else:
            strength = min(1.0, abs(float(source_value)))
            if name == "Volatility state":
                state = (
                    SemanticSignalState.EXPANDING
                    if source_value > 0
                    else SemanticSignalState.CONTRACTING
                    if source_value < 0
                    else SemanticSignalState.NEUTRAL
                )
            elif source_value > 0:
                state = SemanticSignalState.BULLISH
            elif source_value < 0:
                state = SemanticSignalState.BEARISH
            else:
                state = SemanticSignalState.NEUTRAL
    long_value = _group_value(long_groups, group)
    short_value = _group_value(short_groups, group)
    return SemanticSignal(
        name,
        state,
        strength,
        available,
        long_value,
        short_value,
        coverage if available else None,
        coverage if source_names else None,
    )


def _group_value(
    groups: tuple[GroupedContribution, ...] | None,
    group: ExplanationFeatureGroup,
) -> float | None:
    if groups is None:
        return None
    for item in groups:
        if item.semantic_group is group:
            return item.signed_contribution
    return 0.0


def build_semantic_graph(
    snapshot: FeatureSnapshot,
    long_channel: ExplanationChannel | None,
    short_channel: ExplanationChannel | None,
) -> tuple[tuple[SemanticGraphNode, ...], tuple[SemanticGraphEdge, ...]]:
    """Build only traceable feature→group→side contribution→output paths."""
    del snapshot
    nodes: dict[str, SemanticGraphNode] = {}
    edges: dict[str, SemanticGraphEdge] = {}
    for side, channel in ((DecisionSide.LONG, long_channel), (DecisionSide.SHORT, short_channel)):
        if channel is None:
            continue
        output_id = f"output:{side.value}"
        nodes[output_id] = SemanticGraphNode(
            output_id, SemanticGraphNodeType.OUTPUT, side.value, side=side
        )
        for item in channel.contributions:
            if item.contribution is None:
                continue
            feature_id = f"input:{item.feature_name}"
            group_id = f"group:{item.semantic_group.value}"
            contribution_id = f"contribution:{side.value}:{item.feature_name}"
            nodes.setdefault(
                feature_id,
                SemanticGraphNode(
                    feature_id,
                    SemanticGraphNodeType.INPUT_FEATURE,
                    item.feature_name,
                    semantic_group=item.semantic_group,
                ),
            )
            nodes.setdefault(
                group_id,
                SemanticGraphNode(
                    group_id,
                    SemanticGraphNodeType.SEMANTIC_GROUP,
                    item.semantic_group.value,
                    semantic_group=item.semantic_group,
                ),
            )
            nodes[contribution_id] = SemanticGraphNode(
                contribution_id,
                SemanticGraphNodeType.CONTRIBUTION,
                f"{side.value} contribution: {item.feature_name}",
                semantic_group=item.semantic_group,
                side=side,
                value=item.contribution,
            )
            for source, target, relation in (
                (feature_id, group_id, "belongs_to"),
                (group_id, contribution_id, "contributes"),
                (contribution_id, output_id, "supports_output"),
            ):
                edge_id = f"{relation}:{source}:{target}"
                edges[edge_id] = SemanticGraphEdge(
                    edge_id, source, target, relation, item.contribution
                )
    return tuple(nodes[key] for key in sorted(nodes)), tuple(edges[key] for key in sorted(edges))


def _explanation_features(snapshot: FeatureSnapshot) -> tuple[ExplanationFeature, ...]:
    return tuple(
        ExplanationFeature(
            name,
            float(value),
            float(value),
            explanation_feature_group(name),
        )
        for name, value in sorted(snapshot.numeric_features.items())
    )


def _market_context(snapshot: FeatureSnapshot) -> dict[str, str | float | None]:
    features = snapshot.numeric_features

    def value(name: str) -> float | str | None:
        return snapshot.context_features.get(name, features.get(name))

    def first(*names: str) -> float | str | None:
        for name in names:
            result = value(name)
            if result is not None:
                return result
        return None

    return {
        "regime": first("volatility_regime", "liquidity_activity_regime"),
        "trend_state": first("trend_strength", "ema_ordering"),
        "volatility_state": first("volatility_regime", "compression_expansion"),
        "liquidity_activity_state": value("liquidity_activity_regime"),
        "momentum_state": first("momentum_5_norm", "candle_sequence_direction"),
        "vwap_relation": first("price_to_vwap_norm", "price_to_vwap"),
        "candle_trend_context": first("candle_sequence_consistency", "candle_direction"),
    }


def _prediction_id(snapshot: FeatureSnapshot, prediction: Prediction) -> str:
    material = json.dumps(
        {
            "timestamp_utc": prediction.timestamp_utc.isoformat(),
            "model_id": prediction.model_id,
            "feature_schema": snapshot.feature_schema_version,
            "features": sorted(snapshot.numeric_features.items()),
            "p_long": prediction.p_long,
            "p_short": prediction.p_short,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "pred-" + hashlib.sha256(material.encode()).hexdigest()[:24]
