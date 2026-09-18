"""Small derived context graph; raw features remain the sole source of values."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum

from ..domain import Decision, FeatureSnapshot, Prediction

CONTEXT_SCHEMA_VERSION = "context-v0"


class SemanticGroup(StrEnum):
    PRICE = "price"
    TREND = "trend"
    VWAP = "vwap"
    EMA = "ema_structure"
    VOLUME = "volume"
    MICROSTRUCTURE = "microstructure"
    VOLATILITY = "volatility"
    TIME = "time_session"
    PREDICTION = "prediction"
    DECISION = "decision"


_GROUPS = {
    "return_1": SemanticGroup.PRICE, "return_5": SemanticGroup.PRICE,
    "momentum_5": SemanticGroup.PRICE, "price_velocity_1": SemanticGroup.PRICE,
    "session_vwap": SemanticGroup.VWAP, "price_to_vwap": SemanticGroup.VWAP,
    "vwap_slope_5": SemanticGroup.VWAP,
    "ema_9": SemanticGroup.EMA, "ema_20": SemanticGroup.EMA, "ema_50": SemanticGroup.EMA,
    "ema_9_distance": SemanticGroup.EMA, "ema_20_distance": SemanticGroup.EMA,
    "ema_50_distance": SemanticGroup.EMA, "ema_9_slope": SemanticGroup.TREND,
    "ema_20_slope": SemanticGroup.TREND, "ema_50_slope": SemanticGroup.TREND,
    "ema_9_20_spread": SemanticGroup.TREND, "ema_20_50_spread": SemanticGroup.TREND,
    "volume_current": SemanticGroup.VOLUME, "volume_acceleration_1": SemanticGroup.VOLUME,
    "volume_relative_20": SemanticGroup.VOLUME,
    "tick_rate_10": SemanticGroup.MICROSTRUCTURE,
    "tick_velocity_10": SemanticGroup.MICROSTRUCTURE,
    "up_down_balance_10": SemanticGroup.MICROSTRUCTURE,
    "tick_imbalance_10": SemanticGroup.MICROSTRUCTURE,
    "realized_volatility_10": SemanticGroup.VOLATILITY, "recent_range_10": SemanticGroup.VOLATILITY,
    "distance_to_recent_high_10": SemanticGroup.PRICE,
    "distance_to_recent_low_10": SemanticGroup.PRICE,
    "spread": SemanticGroup.MICROSTRUCTURE,
}


@dataclass(frozen=True, slots=True)
class ContextNode:
    node_id: str
    group: SemanticGroup
    name: str
    value: str


@dataclass(frozen=True, slots=True)
class MarketContextGraph:
    timestamp_utc: datetime
    schema_version: str
    context_id: str
    nodes: tuple[ContextNode, ...]
    relationships: tuple[tuple[str, str, str], ...] = ()

    def with_prediction(self, prediction: Prediction) -> "MarketContextGraph":
        return self._with_node(SemanticGroup.PREDICTION, "p_long", prediction.p_long)._with_node(
            SemanticGroup.PREDICTION, "p_short", prediction.p_short
        )

    def with_decision(self, decision: Decision) -> "MarketContextGraph":
        return self._with_node(SemanticGroup.DECISION, "side", decision.side.value)

    def _with_node(self, group: SemanticGroup, name: str, value: object) -> "MarketContextGraph":
        node = _node(group, name, value)
        nodes = tuple(sorted((*self.nodes, node), key=lambda item: item.node_id))
        return replace(self, nodes=nodes)

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "schema_version": self.schema_version,
            "context_id": self.context_id,
            "nodes": [
                {
                    "node_id": node.node_id,
                    "group": node.group.value,
                    "name": node.name,
                    "value": node.value,
                }
                for node in self.nodes
            ],
            "relationships": [list(edge) for edge in self.relationships],
        }


def _node(group: SemanticGroup, name: str, value: object) -> ContextNode:
    text = str(value) if isinstance(value, str) else f"{float(value):.8g}"
    digest = hashlib.sha256(
        f"{CONTEXT_SCHEMA_VERSION}|{group.value}|{name}|{text}".encode()
    ).hexdigest()[:16]
    return ContextNode(f"{group.value}:{name}:{digest}", group, name, text)


def build_context_graph(
    snapshot: FeatureSnapshot, session_id: str | None = None
) -> MarketContextGraph:
    """Transform existing feature values into semantic nodes without recomputation."""
    nodes = [
        _node(_GROUPS.get(name, SemanticGroup.PRICE), name, value)
        for name, value in snapshot.numeric_features.items()
    ]
    nodes.append(_node(SemanticGroup.TIME, "session_id", session_id or "unknown-session"))
    nodes.sort(key=lambda item: item.node_id)
    context_material = "|".join(
        f"{node.group.value}:{node.name}:{node.value}"
        for node in nodes
        if node.group is not SemanticGroup.TIME
    )
    context_id = hashlib.sha256(
        f"{CONTEXT_SCHEMA_VERSION}|{context_material}".encode()
    ).hexdigest()[:20]
    relationships = tuple(
        (nodes[index].node_id, "co-occurs", nodes[index + 1].node_id)
        for index in range(len(nodes) - 1)
    )
    return MarketContextGraph(
        snapshot.timestamp_utc, CONTEXT_SCHEMA_VERSION, context_id, tuple(nodes), relationships
    )


@dataclass(frozen=True, slots=True)
class PatternExperience:
    context_id: str
    occurrence_count: int
    long_observations: int
    short_observations: int
    wins: int
    losses: int
    gross_points: float
    expectancy: float | None
    model_ids: tuple[str, ...]
    sessions: tuple[str, ...]


class PatternExperienceAggregator:
    def __init__(self) -> None:
        self._rows: dict[str, list[tuple[str, str, str, str, float]]] = {}
        self._seen: set[tuple[str, str, str, str, str]] = set()

    def observe(
        self, graph: MarketContextGraph, *, session_id: str, model_id: str,
        side: str, outcome: str | None = None, gross_points: float = 0.0,
    ) -> None:
        key = (graph.context_id, session_id, model_id, graph.timestamp_utc.isoformat(), side)
        if key in self._seen:
            return
        self._seen.add(key)
        self._rows.setdefault(graph.context_id, []).append(
            (session_id, model_id, side, outcome or "UNKNOWN", gross_points)
        )

    def summaries(self) -> tuple[PatternExperience, ...]:
        output = []
        for context_id, rows in sorted(self._rows.items()):
            wins = sum(row[3] == "TP" for row in rows)
            losses = sum(row[3] == "SL" for row in rows)
            points = sum(row[4] for row in rows)
            output.append(PatternExperience(
                context_id, len(rows), sum(row[2] == "LONG" for row in rows),
                sum(row[2] == "SHORT" for row in rows), wins, losses, points,
                points / len(rows) if rows else None,
                tuple(sorted({row[1] for row in rows})), tuple(sorted({row[0] for row in rows})),
            ))
        return tuple(output)
