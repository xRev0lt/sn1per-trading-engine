"""Presentation-only projection and persistent SVG for stored XGBoost explanations."""

from __future__ import annotations

import json
from pathlib import Path

from ..telemetry import ModelLiveTelemetry

GROUPS = (
    "Trend",
    "Momentum",
    "VWAP",
    "Candle Structure",
    "Volatility",
    "Liquidity",
    "Microstructure",
    "Session Context",
)


def brain_payload(telemetry: ModelLiveTelemetry, *, top_n: int = 8) -> dict:
    snapshot, cycle = telemetry.current_snapshot, telemetry.current_cycle
    base = {
        "available": False,
        "status": telemetry.runtime_status.value,
        "mode": "INSPECTING" if telemetry.current_is_historical else "LIVE",
        "prediction_id": snapshot.prediction_id if snapshot else None,
        "reason": "Explanation graph unavailable",
        "nodes": [],
        "edges": [],
        "architecture": None,
    }
    if snapshot is None:
        return base
    if isinstance(snapshot.intelligence_v2, dict):
        base["architecture"] = {
            "directional_groups": [
                "Trend",
                "Momentum",
                "VWAP",
                "Directional Price Structure",
            ],
            "confidence_groups": [
                "Volume",
                "Liquidity",
                "Candle Structure",
                "Market Structure",
                "Microstructure",
                "Volatility",
                "Session Context",
            ],
            "details": snapshot.intelligence_v2,
        }
    base["prediction"] = {
        "p_long": snapshot.p_long,
        "p_short": snapshot.p_short,
        "edge": snapshot.directional_edge,
        "model_signal": cycle.model_signal.value if cycle else snapshot.final_decision.value,
        "final_action": cycle.final_action if cycle else "UNAVAILABLE",
        "decision": cycle.final_action if cycle else "UNAVAILABLE",
        "execution": cycle.execution_status if cycle else "UNAVAILABLE",
    }
    if not snapshot.long_explanation and not snapshot.short_explanation:
        if snapshot.market_context.get("explanation_state") == "PENDING":
            base["reason"] = "Explanation updating"
        return base
    features = {feature.name: feature for feature in snapshot.features}
    channels = {"LONG": snapshot.long_explanation, "SHORT": snapshot.short_explanation}
    contributions = {
        side: {
            c.feature_name: c.contribution
            for c in channel.contributions
            if c.contribution is not None
        }
        if channel
        else {}
        for side, channel in channels.items()
    }
    ranked = sorted(
        set(contributions["LONG"]) | set(contributions["SHORT"]),
        key=lambda name: (
            -sum(abs(values.get(name, 0)) for values in contributions.values()),
            name,
        ),
    )
    selected = ranked[: max(1, min(top_n, 8))]
    nodes, edges = [], []

    def edge(source, target, side, value):
        if value is not None:
            edges.append(
                {
                    "id": f"{source}>{target}:{side}",
                    "source": source,
                    "target": target,
                    "side": side,
                    "value": value,
                    "relation": "signed_raw_margin",
                }
            )

    for rank, name in enumerate(selected):
        feature = features.get(name)
        if feature is None:
            continue
        group = feature.semantic_group.value
        node = {
            "id": f"input:{name}",
            "kind": "feature",
            "label": name,
            "group": group,
            "value": feature.raw_value,
            "transformed": feature.transformed_value,
            "rank": rank,
            "long": contributions["LONG"].get(name),
            "short": contributions["SHORT"].get(name),
        }
        nodes.append(node)
        for side in channels:
            edge(node["id"], f"group:{group}", side, node[side.lower()])
    groups = {
        side: {g.semantic_group.value: g for g in values or ()}
        for side, values in (
            ("LONG", snapshot.grouped_long_contributions),
            ("SHORT", snapshot.grouped_short_contributions),
        )
    }
    observed = {feature.semantic_group.value for feature in snapshot.features}
    if isinstance(snapshot.intelligence_v2, dict):
        group_order = (
            "Trend",
            "Momentum",
            "VWAP",
            "Directional Price Structure",
            ("Other",) if "Other" in observed else (),
        )
        group_order = tuple(item for item in group_order if item)
    else:
        group_order = GROUPS + (("Other",) if "Other" in observed else ())
    forces = []
    for index, name in enumerate(group_order):
        values = {
            side.lower(): groups[side][name].signed_contribution
            if name in groups[side] and name in observed
            else None
            for side in channels
        }
        node = {"id": f"group:{name}", "kind": "group", "label": name, "index": index, **values}
        nodes.append(node)
        nodes.append(node | {"id": f"core:{name}", "kind": "contribution"})
        forces.append((sum(abs(v or 0) for v in values.values()), name))
        for side in channels:
            edge(node["id"], f"core:{name}", side, values[side.lower()])
            edge(f"core:{name}", f"output:{side}", side, values[side.lower()])
    for side, channel in channels.items():
        nodes.append(
            {
                "id": f"output:{side}",
                "kind": "model",
                "side": side,
                "label": f"{side} pressure",
                "value": sum(g.signed_contribution for g in groups[side].values())
                if channel
                else None,
                "probability": snapshot.p_long if side == "LONG" else snapshot.p_short,
                "raw_margin": channel.raw_margin if channel else None,
                "base": channel.base_contribution if channel else None,
            }
        )
    lead = (
        "LONG leads"
        if snapshot.p_long > snapshot.p_short
        else ("SHORT leads" if snapshot.p_short > snapshot.p_long else "Balanced outputs")
    )
    signed = [g.signed_contribution for side in groups.values() for g in side.values()]
    evidence = (
        "Mixed contributions"
        if any(v > 0 for v in signed) and any(v < 0 for v in signed)
        else ("No directional contributions" if not any(signed) else "Aligned contributions")
    )
    return base | {
        "available": bool(selected),
        "nodes": nodes,
        "edges": edges,
        "core": {
            "lead": lead,
            "evidence": evidence,
            "forces": [
                name for value, name in sorted(forces, key=lambda p: (-p[0], p[1]))[:2] if value > 0
            ],
        },
        "focus_count": len(selected),
        "feature_count": len(ranked),
    }


def _assets():
    root = Path(__file__).with_name("brain")
    return tuple(
        (root / name).read_text(encoding="utf-8")
        for name in ("brain.html", "brain.css", "brain.js")
    )


def _component():
    import streamlit as st
    from streamlit.components.v2 import component

    # A renderer belongs to the current app session, not a previous test/runtime.
    if "_model_brain_renderer" not in st.session_state:
        markup, css, js = _assets()
        st.session_state["_model_brain_renderer"] = component(
            "sn1per_model_brain", html=markup, css=css, js=js
        )
    return st.session_state["_model_brain_renderer"]


def render_brain(payload: dict) -> None:
    _component()(data=payload, key="model-live-brain", height=440)


def brain_document(payload: dict) -> str:
    """Standalone artifact executes the exact same renderer used by Streamlit."""
    markup, css, js = _assets()
    code = js.replace("export default function", "function renderBrain", 1)
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    return (
        f"<style>body{{margin:0;background:#0b131e}}{css}</style>{markup}<script>{code}\n"
        f"window.updateBrain = data => renderBrain({{parentElement:document, data}});"
        f"window.updateBrain({data});</script>"
    )
