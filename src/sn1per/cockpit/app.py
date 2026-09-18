"""Product-grade, read-only Streamlit Operations Cockpit."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402, I001
from streamlit.runtime.scriptrunner import get_script_run_ctx  # noqa: E402, I001

from sn1per.cockpit.design_system import (  # noqa: E402, I001
    EmptyState,
    MetricCard,
    PageHeader,
    SectionHeader,
    SessionRibbon,
    SidebarItem,
    StatusCard,
    inject_design_system,
)
from sn1per.cockpit.model_live_view import (  # noqa: E402, I001
    render_model_live_page,
    render_model_live_secondary_page,
)
from sn1per.cockpit.read_model import load_replay_snapshot, load_snapshot  # noqa: E402, I001


st.set_page_config(
    page_title="SN1PER Operations Cockpit",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_design_system()


def display(item: object, prefix: str = "") -> str:
    if item is None or item == "":
        return "UNAVAILABLE"
    if isinstance(item, bool):
        return f"{prefix}{'yes' if item else 'no'}"
    if isinstance(item, float):
        return f"{prefix}{item:.4f}".rstrip("0").rstrip(".")
    return f"{prefix}{item}"


def compact_identifier(item: object) -> str:
    value = display(item)
    if value == "n/a" or len(value) <= 24:
        return value
    return f"{value[:10]}…{value[-8:]}"


def human_age(seconds: object) -> str:
    try:
        raw = max(0.0, float(seconds))
        total = max(0, int(raw))
    except (TypeError, ValueError):
        return "n/a"
    if total < 60:
        return f"{raw:.1f}s" if total < 10 else f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


@st.fragment(run_every=0.2, key="model-live-fast")
def _render_model_live_fast(config_path: str) -> None:
    render_model_live_page(config_path, include_secondary=False)


@st.fragment(run_every=10.0, key="model-live-secondary")
def _render_model_live_secondary(config_path: str) -> None:
    render_model_live_secondary_page(config_path)


def _is_app_test() -> bool:
    context = get_script_run_ctx()
    return context is not None and context.session_id == "test session id"


def runtime_label(status: dict, liveness: str) -> str:
    explicit = str(status.get("runtime_status") or "").upper()
    if explicit in {"STARTING", "DEGRADED", "OFFLINE"}:
        return explicit
    if liveness == "ONLINE":
        return "ONLINE"
    return "DEGRADED" if liveness == "STALE" else "OFFLINE"


def tone(item: object) -> str:
    value = str(item).upper() if item is not None else ""
    if value in {"LONG", "ACCEPTED", "PROMOTED", "COMPLETED_PROMOTED"}:
        return "positive"
    if value in {"SHORT", "REJECTED", "FAILED", "COMPLETED_ARCHIVED"}:
        return "negative"
    if value in {"RUNNING", "STARTING", "LOADING"}:
        return "info"
    return "neutral"


def card(title: str, item: object, *, note: str = "", item_tone: str = "neutral") -> None:
    MetricCard(title, display(item), note=note or None, tone=item_tone)


def details(title: str, values: dict[str, object], *, note: str = "") -> None:
    cells = "".join(
        f"<div><div class='detail-label'>{html.escape(label)}</div>"
        f"<div class='detail-value' title='{html.escape(display(item))}'>"
        f"{html.escape(compact_identifier(item) if 'id' in label.lower() else display(item))}"
        f"</div></div>"
        for label, item in values.items()
    )
    note_html = f"<div class='last-note'>{html.escape(note)}</div>" if note else ""
    st.markdown(
        f"<div class='panel'><div class='panel-title'>{html.escape(title)}</div>"
        f"<div class='detail-grid'>{cells}</div>{note_html}</div>",
        unsafe_allow_html=True,
    )


def metrics(items: tuple[tuple[str, object], ...]) -> None:
    cols = st.columns(len(items))
    for col, (label, item) in zip(cols, items):
        with col:
            st.metric(label, display(item))


def table(records: list[dict], fields: tuple[tuple[str, str], ...]) -> None:
    rows = [
        {
            label: compact_identifier(record.get(key))
            if "id" in key.lower() or "candidate" in key.lower()
            else display(record.get(key))
            for label, key in fields
        }
        for record in records
    ]
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True, height=min(260, 38 + 35 * len(rows)))
    else:
        EmptyState("No recent telemetry", detail="No bounded telemetry records are available.")


@st.cache_data(ttl=2, show_spinner=False)
def snapshot(config: str, limit: int) -> dict:
    return load_snapshot(config, limit=limit)


@st.cache_data(ttl=2, show_spinner=False)
def replay_snapshot(path: str, limit: int) -> dict:
    return load_replay_snapshot(path, limit=limit)


def _health_state(data: dict, runtime: str) -> str:
    diagnostics = data.get("diagnostics", {})
    if diagnostics.get("errors"):
        return "ERROR"
    if runtime in {"OFFLINE", "DEGRADED"} or data.get("liveness") == "STALE":
        return "DEGRADED"
    if diagnostics.get("warnings"):
        return "DEGRADED"
    return "READY"


def _market_summary(data: dict) -> tuple[str, str, str, str, str]:
    intelligence = data.get("market_intelligence", {})
    if not intelligence.get("available"):
        return ("UNAVAILABLE", "UNAVAILABLE", "UNAVAILABLE", "UNAVAILABLE", "UNAVAILABLE")
    state = intelligence.get("state", {})
    concepts = state.get("concepts", {}) if isinstance(state, dict) else {}
    return tuple(
        display(concepts.get(key))
        for key in ("direction", "structure", "volatility", "activity", "scale_alignment")
    )


def _render_attention(data: dict, runtime: str, historical: bool) -> None:
    diagnostics = data.get("diagnostics", {})
    alerts = [str(item) for item in diagnostics.get("errors", [])]
    alerts.extend(str(item) for item in diagnostics.get("warnings", []))
    if runtime in {"OFFLINE", "DEGRADED"}:
        alerts.append(f"{runtime}: runtime telemetry is not current")
    elif data.get("liveness") == "STALE":
        alerts.append("STALE: heartbeat is outside the live freshness window")
    lifecycle = data.get("status", {}).get("opportunity_lifecycle", {})
    block_reason = lifecycle.get("last_eligibility_reason") if isinstance(lifecycle, dict) else None
    if block_reason and "block" in str(block_reason).lower():
        alerts.append(f"BLOCKED: {block_reason}")
    if historical and not alerts:
        alerts.append("Last known telemetry is historical")
    if alerts:
        st.markdown(
            "<div class='sn-attention'><strong>⚠ Attention</strong>"
            + "<br>".join(html.escape(item) for item in alerts[:5])
            + "</div>",
            unsafe_allow_html=True,
        )


def _render_primary_intelligence(data: dict, status: dict, historical: bool) -> None:
    intelligence = data.get("market_intelligence", {})
    direction, structure, volatility, activity, agreement = _market_summary(data)
    state = intelligence.get("state") or {} if isinstance(intelligence, dict) else {}
    quality = intelligence.get("data_quality_state") or state.get("data_quality_state")
    model_id = status.get("active_model_id")
    model_version = status.get("model_version") or status.get("model_maturity")
    decision = None if historical else status.get("current_decision")
    p_long = None if historical else status.get("p_long")
    p_short = None if historical else status.get("p_short")
    edge = (
        p_long - p_short
        if isinstance(p_long, (int, float)) and isinstance(p_short, (int, float))
        else None
    )
    position = status.get("position") if isinstance(status.get("position"), dict) else {}
    unrealized = position.get("unrealized_pnl", position.get("unrealized_points"))
    trade = status.get("trade_result") if isinstance(status.get("trade_result"), dict) else {}
    trade_result = trade.get("status", trade.get("stage"))
    market_label = _market_summary_label(direction, structure, volatility, activity)
    SectionHeader("Primary intelligence")
    cols = st.columns((1.2, 1.25, 1.1))
    with cols[0]:
        st.markdown(
            f"<div class='sn-primary-panel'><div class='sn-primary-heading'>"
            f"<span class='sn-primary-icon'>◌</span><h3>Market intelligence</h3></div>"
            f"<div class='sn-primary-value'>{html.escape(direction)}</div>"
            f"<div class='sn-primary-summary'>"
            f"{html.escape(market_label)}</div>"
            f"<div class='sn-primary-meta'>Structure: {html.escape(structure)}<br>"
            f"Volatility: {html.escape(volatility)} / Activity: {html.escape(activity)}<br>"
            f"Agreement: {html.escape(agreement)}<br>"
            f"Data quality: {html.escape(display(quality))}</div></div>",
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            f"<div class='sn-primary-panel'><div class='sn-primary-heading'>"
            f"<span class='sn-primary-icon'>◇</span><h3>Model intelligence</h3></div>"
            f"<div class='sn-primary-value'>{html.escape(display(decision))}</div>"
            f"<div class='sn-primary-summary'>p_long {html.escape(display(p_long))} / "
            f"p_short {html.escape(display(p_short))} / edge {html.escape(display(edge))}</div>"
            f"<div class='sn-primary-meta'>"
            f"Confidence: {html.escape(display(status.get('confidence')))}<br>"
            f"Model: {html.escape(compact_identifier(model_id))}<br>"
            f"Version: {html.escape(display(model_version))}</div></div>",
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            f"<div class='sn-primary-panel'><div class='sn-primary-heading'>"
            f"<span class='sn-primary-icon'>▣</span><h3>Position / execution</h3></div>"
            f"<div class='sn-primary-value'>{html.escape(display(position.get('state')))}</div>"
            f"<div class='sn-primary-summary'>{html.escape(display(position.get('side')))} / "
            f"qty {html.escape(display(position.get('quantity')))}</div>"
            f"<div class='sn-primary-meta'>"
            f"Entry: {html.escape(display(position.get('entry')))}<br>"
            f"TP: {html.escape(display(position.get('tp')))} / "
            f"SL: {html.escape(display(position.get('sl')))}<br>"
            f"Unrealized P&amp;L: {html.escape(display(unrealized))}<br>"
            f"Last execution: {html.escape(display(trade_result))}</div></div>",
            unsafe_allow_html=True,
        )


def _market_summary_label(direction: str, structure: str, volatility: str, activity: str) -> str:
    values = [item for item in (direction, volatility, structure, activity) if item != "n/a"]
    return " · ".join(values) if values else "UNAVAILABLE"


def _render_session_ribbon(data: dict) -> None:
    session = data.get("session", {})
    today = data.get("today", {})
    values = (
        ("Events", session.get("observed_events")),
        ("Ready", session.get("ready_feature_snapshots")),
        ("Predictions", session.get("predictor_invocations")),
        ("Eligible", session.get("eligible_opportunities")),
        ("LONG", session.get("decisions", {}).get("LONG")),
        ("SHORT", session.get("decisions", {}).get("SHORT")),
        ("NONE", session.get("decisions", {}).get("NONE")),
        ("Trades", today.get("trades")),
        ("W/L", f"{display(today.get('wins'))}/{display(today.get('losses'))}"),
        ("Realized", today.get("points")),
    )
    SectionHeader("Session context")
    SessionRibbon(tuple((label, display(value)) for label, value in values))


def _render_status_cards(data: dict, status: dict, runtime: str) -> None:
    model_id = status.get("active_model_id")
    learning = data.get("learning", {})
    market_state = status.get("market_state")
    cards = (
        ("◉", "Runtime", runtime, runtime),
        ("⌁", "Symbol", status.get("symbol"), "REAL" if status.get("symbol") else "UNAVAILABLE"),
        ("◇", "Active model", compact_identifier(model_id), "READY" if model_id else "UNAVAILABLE"),
        (
            "♢",
            "Maturity",
            status.get("model_maturity"),
            "READY" if status.get("model_maturity") else "UNAVAILABLE",
        ),
        (
            "♥",
            "Heartbeat",
            human_age(data.get("heartbeat_age_seconds")),
            "READY" if data.get("heartbeat_age_seconds") is not None else "UNAVAILABLE",
        ),
        ("▤", "Learning", learning.get("state"), learning.get("state") or "UNAVAILABLE"),
        ("⌂", "Market", market_state, "READY" if market_state else "UNAVAILABLE"),
    )
    st.markdown("<div class='sn-status-card-row'>", unsafe_allow_html=True)
    cols = st.columns(7)
    for col, (icon, label, value, state) in zip(cols, cards):
        with col:
            if runtime != "ONLINE" and state not in {"UNAVAILABLE", "OFFLINE"}:
                state = "STALE"
            StatusCard(icon, label, display(value), state)
    st.markdown("</div>", unsafe_allow_html=True)


def _render_market_status(data: dict, status: dict, runtime: str) -> None:
    intelligence = data.get("market_intelligence", {})
    state = intelligence.get("state") if isinstance(intelligence, dict) else {}
    scales = intelligence.get("scales", []) if isinstance(intelligence, dict) else []
    timeframe = scales[-1].get("timeframe") if scales else None
    quality = intelligence.get("data_quality_state") or (state or {}).get("data_quality_state")
    session_state = status.get("session_state") or status.get("market_session_state")
    cards = (
        ("⌁", "Symbol", status.get("symbol"), "REAL" if status.get("symbol") else "UNAVAILABLE"),
        (
            "◉",
            "Market status",
            status.get("market_state"),
            "REAL" if status.get("market_state") else "UNAVAILABLE",
        ),
        ("◷", "Primary timeframe", timeframe, "DERIVED" if timeframe else "UNAVAILABLE"),
        (
            "◌",
            "MarketState",
            (state or {}).get("concepts", {}).get("trend"),
            "DERIVED" if state else "UNAVAILABLE",
        ),
        ("▤", "Data quality", quality, "DERIVED" if quality else "UNAVAILABLE"),
        ("◈", "Context / session", session_state, "REAL" if session_state else "UNAVAILABLE"),
    )
    st.markdown("<div class='sn-status-card-row'>", unsafe_allow_html=True)
    cols = st.columns(6)
    for col, (icon, label, value, state_value) in zip(cols, cards):
        with col:
            if runtime != "ONLINE" and state_value not in {"OFFLINE", "UNAVAILABLE"}:
                state_value = "STALE"
            StatusCard(icon, label, display(value), state_value)
    st.markdown("</div>", unsafe_allow_html=True)


def _market_chart(data: dict) -> None:
    records = data.get("streams", {}).get("market_events", [])
    candles = [
        {
            "timestamp": record.get("timestamp_utc"),
            "open": record.get("open"),
            "high": record.get("high"),
            "low": record.get("low"),
            "close": record.get("close"),
        }
        for record in records
        if all(
            isinstance(record.get(key), (int, float)) for key in ("open", "high", "low", "close")
        )
    ]
    if candles:
        st.vega_lite_chart(
            candles[-160:],
            {
                "width": "container",
                "height": 360,
                "layer": [
                    {
                        "mark": {"type": "rule", "color": "#62b0ff"},
                        "encoding": {
                            "x": {"field": "timestamp", "type": "temporal"},
                            "y": {"field": "low", "type": "quantitative", "scale": {"zero": False}},
                            "y2": {"field": "high"},
                        },
                    },
                    {
                        "mark": {"type": "bar", "size": 7},
                        "encoding": {
                            "x": {"field": "timestamp", "type": "temporal"},
                            "y": {
                                "field": "open",
                                "type": "quantitative",
                                "scale": {"zero": False},
                            },
                            "y2": {"field": "close"},
                            "color": {
                                "condition": {
                                    "test": "datum.close >= datum.open",
                                    "value": "#39d98a",
                                },
                                "value": "#ff6b7a",
                            },
                        },
                    },
                ],
            },
            width="stretch",
        )
        return
    rows = []
    for record in records:
        if not isinstance(record.get("last"), (int, float)):
            continue
        row = {"last": record["last"], "timestamp": record.get("timestamp_utc")}
        for key in ("ema_9", "ema_20", "ema_50", "vwap"):
            value = record.get(key)
            if isinstance(value, (int, float)):
                row[key] = value
        rows.append(row)
    if rows:
        st.vega_lite_chart(
            rows[-160:],
            {
                "height": 340,
                "mark": {"type": "line", "point": len(rows) < 5},
                "transform": [
                    {"fold": sorted({key for row in rows for key in row if key != "timestamp"})}
                ],
                "encoding": {
                    "x": {"field": "timestamp", "type": "temporal", "title": "Market time"},
                    "y": {
                        "field": "value",
                        "type": "quantitative",
                        "title": "Price",
                        "scale": {"zero": False},
                    },
                    "color": {"field": "key", "type": "nominal", "title": None},
                    "tooltip": [
                        {"field": "timestamp", "type": "temporal"},
                        {"field": "value", "type": "quantitative"},
                    ],
                },
            },
            width="stretch",
        )
    else:
        EmptyState("UNAVAILABLE", detail="No valid market events for the chart.")


def render_market_page() -> None:
    data = replay_snapshot(replay_path, replay_events) if replay_path else snapshot(config, limit)
    status = data["status"]
    runtime = runtime_label(status, data["liveness"])
    intelligence = data.get("market_intelligence", {})
    state = intelligence.get("state") if isinstance(intelligence, dict) else {}
    concepts = (state or {}).get("concepts", {})
    features = (state or {}).get("features", {})
    market = data.get("market", {})
    stale = data["liveness"] != "ONLINE"

    PageHeader(
        "Mercado",
        eyebrow="SN1PER / MARKET",
        subtitle="Estrutura de mercado em tempo real · leitura de contexto e microestrutura",
        state=runtime,
        metadata={"Refresh": "2s", "Heartbeat age": human_age(data.get("heartbeat_age_seconds"))},
    )
    _render_market_status(data, status, runtime)
    if stale:
        st.markdown(
            "<div class='sn-attention'><strong>⚠ STALE</strong>"
            "Market telemetry is outside the freshness window.</div>",
            unsafe_allow_html=True,
        )

    SectionHeader("Market canvas")
    canvas, rail = st.columns((2.6, 1))
    with canvas:
        st.markdown(
            f"<div class='sn-panel'><div class='sn-panel-title'>⌁ Structure · "
            f"{html.escape(display(status.get('symbol')))}</div>",
            unsafe_allow_html=True,
        )
        _market_chart(data)
        st.markdown("</div>", unsafe_allow_html=True)
    with rail:
        details(
            "Market state",
            {
                "Trend": concepts.get("trend"),
                "Direction": concepts.get("direction"),
                "Structure": concepts.get("structure"),
                "VWAP relation": concepts.get("vwap_relation"),
                "EMA structure": concepts.get("ema_structure"),
                "Regime": concepts.get("regime"),
            },
        )
        details(
            "Context / freshness",
            {
                "Last": market.get("last"),
                "Spread": market.get("spread"),
                "Volume": market.get("volume"),
                "Data quality": intelligence.get("data_quality_state"),
                "Heartbeat age": human_age(data.get("heartbeat_age_seconds")),
                "Flags": ", ".join(market.get("flags") or ()) or None,
                "Candle geometry": concepts.get("candle_structure"),
                "Recent high": market.get("recent_high"),
                "Recent low": market.get("recent_low"),
            },
        )

    with st.expander("Structure, activity and multi-timescale details", expanded=False):
        SectionHeader("Primary intelligence")
        analytics = st.columns(3)
        with analytics[0]:
            details(
                "Structure",
                {
                    "Direction": concepts.get("direction"),
                    "Trend / balance": concepts.get("trend"),
                    "VWAP relation": concepts.get("vwap_relation"),
                    "EMA structure": concepts.get("ema_structure"),
                    "Breakout": concepts.get("breakout"),
                    "Pullback": concepts.get("pullback"),
                    "Failure": concepts.get("failure"),
                },
            )
        with analytics[1]:
            details(
                "Activity / volatility",
                {
                    "Activity": concepts.get("activity"),
                    "Volatility": concepts.get("volatility"),
                    "Range": concepts.get("range"),
                    "Velocity": features.get("price_velocity"),
                    "Acceleration": features.get("price_acceleration"),
                    "Imbalance": features.get("tick_imbalance"),
                },
            )
        with analytics[2]:
            scale_rows = {
                f"{item.get('timeframe')} direction": item.get("direction")
                for item in intelligence.get("scales", [])
            }
            details(
                "Multi-timescale", scale_rows | {"Agreement": intelligence.get("scale_alignment")}
            )
        SectionHeader("Deterministic market summary")
        summary = intelligence.get("summary") if isinstance(intelligence, dict) else None
        if summary:
            st.markdown(
                "<div class='sn-panel'><div class='sn-primary-summary'>"
                f"{html.escape(summary)}</div>"
                "<div class='sn-primary-meta'>"
                f"{html.escape(str(intelligence.get('reason') or 'UNAVAILABLE'))}"
                "</div></div>",
                unsafe_allow_html=True,
            )
        else:
            EmptyState(
                "INSUFFICIENT_HISTORY", detail="A complete market state requires valid events."
            )


def _render_operations_status(data: dict, status: dict, runtime: str) -> None:
    position = status.get("position") if isinstance(status.get("position"), dict) else {}
    diagnostics = data.get("diagnostics", {})
    bridge = "CONNECTED" if diagnostics.get("mt5_connected") else "UNAVAILABLE"
    cards = (
        ("◉", "Runtime", runtime, runtime),
        ("⌁", "Symbol", status.get("symbol"), "REAL" if status.get("symbol") else "UNAVAILABLE"),
        (
            "◇",
            "Active model",
            compact_identifier(status.get("active_model_id")),
            "READY" if status.get("active_model_id") else "UNAVAILABLE",
        ),
        ("▣", "Position state", position.get("state"), position.get("state") or "UNAVAILABLE"),
        (
            "♡",
            "Risk state",
            status.get("risk_state"),
            "REAL" if status.get("risk_state") else "UNAVAILABLE",
        ),
        (
            "⌁",
            "Execution bridge",
            bridge,
            "REAL" if diagnostics.get("mt5_connected") else "UNAVAILABLE",
        ),
    )
    st.markdown("<div class='sn-status-card-row'>", unsafe_allow_html=True)
    cols = st.columns(6)
    for col, (icon, label, value, state_value) in zip(cols, cards):
        with col:
            if runtime != "ONLINE" and state_value not in {"OFFLINE", "UNAVAILABLE"}:
                state_value = "STALE"
            StatusCard(icon, label, display(value), state_value)
    st.markdown("</div>", unsafe_allow_html=True)


def _operation_attention(data: dict, runtime: str) -> None:
    diagnostics = data.get("diagnostics", {})
    alerts = [str(item) for item in diagnostics.get("errors", [])]
    blocked = [
        row.get("reason")
        for row in data.get("operations", [])
        if str(row.get("stage", "")).upper() in {"BLOCKED", "REJECTED"} and row.get("reason")
    ]
    alerts.extend(str(item) for item in blocked[-2:])
    if runtime in {"OFFLINE", "DEGRADED"}:
        alerts.append(f"{runtime}: execution telemetry is not current")
    if alerts:
        st.markdown(
            "<div class='sn-attention'><strong>⚠ Attention</strong>"
            + "<br>".join(html.escape(item) for item in alerts[:4])
            + "</div>",
            unsafe_allow_html=True,
        )


def _select_sidebar_page(page: str) -> None:
    st.session_state["primary_page"] = page


def render_operations_page() -> None:
    data = replay_snapshot(replay_path, replay_events) if replay_path else snapshot(config, limit)
    status = data["status"]
    runtime = runtime_label(status, data["liveness"])
    position = status.get("position") if isinstance(status.get("position"), dict) else {}
    trade = status.get("trade_result") if isinstance(status.get("trade_result"), dict) else {}
    today = data.get("today", {})
    operations = data.get("operations", [])
    counts = {
        "Eligible": sum(row.get("eligibility") is True for row in operations),
        "Attempted": sum(row.get("execution_attempted") is True for row in operations),
        "Blocked": sum(str(row.get("stage", "")).upper() == "BLOCKED" for row in operations),
        "Skipped": sum(str(row.get("stage", "")).upper() == "NONE" for row in operations),
    }

    PageHeader(
        "Operações",
        eyebrow="SN1PER / OPERATIONS",
        subtitle="Execução, controle de posições e ciclo completo de decisões",
        state=runtime,
        metadata={"Refresh": "2s", "Heartbeat age": human_age(data.get("heartbeat_age_seconds"))},
    )
    _render_operations_status(data, status, runtime)
    _operation_attention(data, runtime)

    SectionHeader("Primary operations")
    primary = st.columns((1.15, 1.05, 1.15))
    with primary[0]:
        details(
            "Position / execution",
            {
                "State": position.get("state"),
                "Side": position.get("side"),
                "Qty": position.get("quantity"),
                "Entry": position.get("entry"),
                "TP": position.get("tp"),
                "SL": position.get("sl"),
                "Current price": position.get("current_price", data.get("market", {}).get("last")),
                "Unrealized P&L": position.get("unrealized_pnl", position.get("unrealized_points")),
                "Order status": trade.get("status", trade.get("stage")),
                "Execution ID": trade.get("execution_id", trade.get("order_id")),
                "Execution mode": trade.get("execution_mode"),
            },
        )
    with primary[1]:
        latest = operations[-1] if operations else {}
        details(
            "Decision / eligibility",
            {
                **counts,
                "Current / last decision": latest.get("side"),
                "Edge": latest.get("edge"),
                "p_long": latest.get("p_long"),
                "p_short": latest.get("p_short"),
                "Reason": latest.get("reason"),
            },
        )
    with primary[2]:
        details(
            "Session performance",
            {
                "Trades": today.get("trades"),
                "Wins": today.get("wins"),
                "Losses": today.get("losses"),
                "Breakeven": today.get("breakeven"),
                "Realized points": today.get("points"),
                "Expectancy": today.get("expectancy"),
                "Best trade": today.get("best_trade"),
                "Worst trade": today.get("worst_trade"),
                "Streak": today.get("streak"),
            },
        )

    SectionHeader("Operational timeline")
    table(
        operations[-8:],
        (
            ("Timestamp", "timestamp"),
            ("Side", "side"),
            ("Score", "edge"),
            ("Decision", "side"),
            ("Attempted", "execution_attempted"),
            ("Result", "stage"),
            ("Reason", "reason"),
            ("Price", "entry"),
            ("Qty", "quantity"),
            ("ID", "execution_id"),
        ),
    )

    with st.expander("Risk, reconciliation and execution health", expanded=False):
        SectionHeader("Risk & health")
        lower = st.columns(4)
        diagnostics = data.get("diagnostics", {})
        risk = status.get("risk") if isinstance(status.get("risk"), dict) else {}
        reconciliation = (
            status.get("reconciliation") if isinstance(status.get("reconciliation"), dict) else {}
        )
        with lower[0]:
            details(
                "Risk guards",
                {
                    "Position guard": risk.get("position_guard"),
                    "Exposure": risk.get("exposure"),
                    "Risk limit": risk.get("limit"),
                    "Blocked reason": risk.get("blocked_reason"),
                },
            )
        with lower[1]:
            details(
                "Reconciliation",
                {
                    "Status": reconciliation.get("status"),
                    "Pending divergences": reconciliation.get("pending_divergences"),
                    "Last reconciliation": reconciliation.get("last_reconciliation"),
                },
            )
        with lower[2]:
            details(
                "Position limits",
                {
                    "Current exposure": risk.get("exposure"),
                    "Symbol limit": risk.get("symbol_limit"),
                    "Total limit": risk.get("total_limit"),
                    "Utilization": risk.get("utilization"),
                },
            )
        with lower[3]:
            details(
                "Execution health",
                {
                    "Connectivity": diagnostics.get("mt5_connected"),
                    "Last result": trade.get("status", trade.get("stage")),
                    "Latency": trade.get("latency"),
                    "Errors": len(diagnostics.get("errors", [])),
                    "Warnings": len(diagnostics.get("warnings", [])),
                },
            )


with st.sidebar:
    st.markdown(
        "<div class='sn-sidebar-brand'><span class='sn-sidebar-brand-icon'>◈</span>"
        "<div><strong>SN1PER</strong><small>Operations cockpit</small></div></div>",
        unsafe_allow_html=True,
    )
    primary_page = SidebarItem(
        "Navigate",
        ("Cockpit", "Market", "Operations", "Model Live", "Learning", "Experience", "System"),
    )
    st.session_state["_cockpit_route"] = primary_page
    st.markdown("<div class='sn-sidebar-section'>Workspace</div>", unsafe_allow_html=True)
    sidebar_pages = (
        ("Cockpit", "Cockpit"),
        ("Mercado", "Market"),
        ("Operações", "Operations"),
        ("Learning", "Learning"),
        ("Experience", "Experience"),
        ("Sistema", "System"),
        ("Model Live View", "Model Live"),
    )
    for item, target in sidebar_pages:
        active = " active" if target and target == primary_page else ""
        if target:
            st.button(
                f"▸ {item}",
                key=f"sidebar_{target}",
                on_click=_select_sidebar_page,
                args=(target,),
                type="primary" if active else "secondary",
                width="stretch",
            )
        else:
            st.markdown(
                f"<div class='sn-sidebar-nav-item{active}'>▸ {item}</div>",
                unsafe_allow_html=True,
            )
    with st.expander("Advanced settings"):
        config = st.text_input(
            "Config path", os.environ.get("SN1PER_COCKPIT_CONFIG", "sn1per.yaml")
        )
        limit = st.slider("Recent telemetry records", 25, 250, 80)
        replay_path = st.text_input("Replay Parquet path", "")
        replay_events = st.slider("Replay events", 1, 1000, 100)
        st.caption("Bounded reads only; no runtime state is changed.")
    sidebar_summary = st.empty()
    st.markdown(
        "<div class='sn-sidebar-footer'>v0.1.0 · READ-ONLY<br>Local-first telemetry</div>",
        unsafe_allow_html=True,
    )


@st.fragment(run_every="2s")
def render_live_cockpit() -> None:
    data = replay_snapshot(replay_path, replay_events) if replay_path else snapshot(config, limit)
    status = data["status"]
    runtime = runtime_label(status, data["liveness"])
    historical = runtime == "OFFLINE" or data["liveness"] == "STALE"
    offline = runtime == "OFFLINE"
    prefix = "Last " if historical else ""
    market = data["market"]
    today = data.get("today", {})
    sidebar_summary.markdown(
        "<div class='sn-sidebar-summary'><div class='sn-sidebar-section'>Session / today</div>"
        f"Events&nbsp; {html.escape(display(data.get('session', {}).get('observed_events')))}<br>"
        f"Trades&nbsp; {html.escape(display(today.get('trades')))}<br>"
        f"W/L&nbsp; {html.escape(display(today.get('wins')))} / "
        f"{html.escape(display(today.get('losses')))}<br>"
        f"Realized&nbsp; {html.escape(display(today.get('points')))}</div>",
        unsafe_allow_html=True,
    )

    PageHeader(
        "Sn1per Operations Cockpit",
        eyebrow="SN1PER / COCKPIT",
        subtitle="Read-only runtime overview; DERIVED telemetry; offline values are STALE",
        state=runtime,
        metadata={"Refresh": "2s", "Heartbeat age": human_age(data.get("heartbeat_age_seconds"))},
    )
    _render_status_cards(data, status, runtime)
    _render_attention(data, runtime, historical)
    _render_primary_intelligence(data, status, historical)
    _render_session_ribbon(data)
    if historical:
        st.warning(
            f"{runtime} · Last seen {human_age(data['heartbeat_age_seconds'])} ago · "
            f"{'current runtime telemetry unavailable' if offline else 'heartbeat is stale'}"
        )

    with st.expander("Execution and market details", expanded=False):
        opportunity_lifecycle = (
            status.get("opportunity_lifecycle")
            if isinstance(status.get("opportunity_lifecycle"), dict)
            else {}
        )
        details(
            "Opportunity lifecycle",
            {
                "Cooldown": (
                    None
                    if historical
                    else "ACTIVE"
                    if opportunity_lifecycle.get("cooldown_active")
                    else "ELAPSED"
                ),
                "Remaining seconds": (
                    None if historical else opportunity_lifecycle.get("cooldown_remaining_seconds")
                ),
                "Previous side": (
                    None if historical else opportunity_lifecycle.get("previous_trade_side")
                ),
                "Same-thesis re-entries": (
                    None if historical else opportunity_lifecycle.get("same_thesis_reentry_count")
                ),
                "Last exit": (
                    None if historical else opportunity_lifecycle.get("last_exit_timestamp_utc")
                ),
                "Thesis ID": None if historical else opportunity_lifecycle.get("current_thesis_id"),
                "Block reason": (
                    None if historical else opportunity_lifecycle.get("last_eligibility_reason")
                ),
            },
            note="Current lifecycle state" if not historical else "Unavailable",
        )

        trade = status.get("trade_result") if isinstance(status.get("trade_result"), dict) else {}
        if not trade and data["operations"]:
            trade = data["operations"][-1]
        SectionHeader("Execution")
        details(
            "Latest Execution Attempt",
            {
                "Status": trade.get("status", trade.get("stage")),
                "Attempted": trade.get("execution_attempted", trade.get("submission_attempted")),
                "Reason": trade.get("reason"),
                "Retcode": trade.get("mt5_retcode", trade.get("retcode")),
                "Filling mode": trade.get("filling_mode"),
                "Side": trade.get("side"),
                "Qty": trade.get("quantity"),
                "Entry": trade.get("entry_price", trade.get("entry")),
                "TP": trade.get("target_price", trade.get("TP")),
                "SL": trade.get("stop_price", trade.get("SL")),
            },
            note="Historical attempt" if historical else "Most recent runtime attempt",
        )

        SectionHeader("Operational detail / market telemetry")
        market_cols = st.columns((2, 1, 1))
        with market_cols[0]:
            st.markdown(
                f"<div class='panel'><div class='panel-title'>"
                f"{'Last price' if historical else 'Recent price'}</div>",
                unsafe_allow_html=True,
            )
            prices = [
                record.get("last")
                for record in data["streams"]["market_events"]
                if isinstance(record.get("last"), (int, float))
            ]
            if prices:
                st.line_chart({"last": prices}, height=190)
            else:
                st.markdown(
                    "<div class='empty'>No recent price telemetry.</div>", unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)
        with market_cols[1]:
            details(
                f"{prefix}Market context",
                {
                    "Bid": market.get("bid"),
                    "Ask": market.get("ask"),
                    "Last": market.get("last"),
                    "Spread": market.get("spread"),
                    "VWAP": market.get("vwap"),
                    "Volume": market.get("volume"),
                },
            )
        with market_cols[2]:
            details(
                "Trend / motion",
                {
                    "EMA 9": market.get("ema_9"),
                    "EMA 20": market.get("ema_20"),
                    "EMA 50": market.get("ema_50"),
                    "Volatility": market.get("volatility"),
                    "Momentum": market.get("momentum"),
                    "Velocity": market.get("velocity"),
                },
            )


@st.fragment(run_every="2s")
def render_workspace_page() -> None:
    data = snapshot(config, limit)
    status = data["status"]
    learning = data["learning"]
    lifecycle = data["lifecycle"][-1] if data["lifecycle"] else {}
    runtime = runtime_label(status, data["liveness"])
    PageHeader(
        primary_page,
        eyebrow="SN1PER / WORKSPACE",
        state=runtime,
        subtitle={
            "Learning": "Model lifecycle, evaluation and promotion evidence",
            "Experience": "Observed market experience and counterfactual outcomes",
            "System": "Runtime ownership, connectivity and diagnostics",
        }[primary_page],
    )
    st.caption(
        "DERIVED from persisted telemetry; missing values are UNAVAILABLE. "
        "STALE / OFFLINE values are historical observations."
    )
    if primary_page == "Learning":
        SectionHeader("Operational detail / learning")
        learning_cols = st.columns(4)
        with learning_cols[0]:
            details(
                "Readiness",
                {
                    "State": learning.get("state"),
                    "REAL finalized": learning.get("real_examples"),
                    "Pending": learning.get("pending_real_examples"),
                    "Trigger eligible": learning.get("learning_trigger_eligible"),
                },
            )
        with learning_cols[1]:
            details(
                "Candidate",
                {
                    "Candidate ID": learning.get("candidate_id")
                    or learning.get("latest_candidate_id"),
                    "Worker PID": learning.get("worker_pid"),
                    "Candidate score": learning.get("candidate_score"),
                    "ACTIVE score": learning.get("active_score"),
                },
            )
        with learning_cols[2]:
            details(
                "Lifecycle result",
                {
                    "Decision": learning.get("decision") or lifecycle.get("event"),
                    "Improvement": learning.get("net_improvement"),
                    "Reason": learning.get("reason") or lifecycle.get("promotion_reason"),
                    "Completed": learning.get("completed_at"),
                },
            )
        with learning_cols[3]:
            details(
                "Model transition",
                {
                    "ACTIVE before": learning.get("active_model_before"),
                    "ACTIVE after": learning.get("active_model_after"),
                    "Current ACTIVE": status.get("active_model_id"),
                    "Maturity": status.get("model_maturity"),
                },
            )
        evaluation = (
            lifecycle.get("evaluation") if isinstance(lifecycle.get("evaluation"), dict) else {}
        )
        st.caption("ACTIVE serves decisions; CANDIDATE is evaluated before promotion.")
        with st.expander("Evaluation and audit details"):
            learning_cols = st.columns(4)
            learning_cards = (
                (
                    learning_cols[0],
                    "ACTIVE",
                    {
                        "Model ID": status.get("active_model_id"),
                        "Score": learning.get("active_score", evaluation.get("active_score")),
                    },
                ),
                (
                    learning_cols[1],
                    "CANDIDATE",
                    {
                        "Model ID": learning.get("candidate_id"),
                        "Score": learning.get("candidate_score", evaluation.get("candidate_score")),
                    },
                ),
                (
                    learning_cols[2],
                    "Decision",
                    {
                        "State": learning.get("decision", lifecycle.get("event")),
                        "Net improvement": learning.get(
                            "net_improvement", evaluation.get("net_improvement")
                        ),
                    },
                ),
                (
                    learning_cols[3],
                    "Audit",
                    {
                        "Reason": learning.get("reason")
                        or lifecycle.get("promotion_reason")
                        or evaluation.get("reason"),
                        "REAL": learning.get("real_examples"),
                        "Completed": learning.get("completed_at") or lifecycle.get("timestamp_utc"),
                    },
                ),
            )
            for column, title, values in learning_cards:
                with column:
                    details(title, values)
        table(
            data["lifecycle"],
            (
                ("Timestamp", "timestamp_utc"),
                ("Event", "event"),
                ("Candidate", "candidate_id"),
                ("Score", "promotion_score"),
                ("Reason", "promotion_reason"),
                ("ACTIVE before", "active_model_before"),
                ("ACTIVE after", "active_model_after"),
            ),
        )
    elif primary_page == "Experience":
        experience = data["experience"]
        counterfactual = experience["counterfactual"]
        st.markdown("**Counterfactual experience** · finalized labels only")
        metrics(
            (
                ("Finalized", len(experience["finalized_recent"])),
                ("TP", experience["counts_recent"]["TP"]),
                ("SL", experience["counts_recent"]["SL"]),
                ("Ambiguous", experience["counts_recent"]["AMBIGUOUS"]),
                ("Unresolved", experience["counts_recent"]["UNRESOLVED"]),
                ("CF points", counterfactual["points"]),
                ("CF expectancy", counterfactual["expectancy"]),
            )
        )
        st.caption(
            "Counterfactual outcomes are not executed trades and never contribute "
            "to realized points."
        )
        table(
            data["experience"]["real_labels_recent"],
            (
                ("Timestamp", "timestamp_utc"),
                ("Side", "side"),
                ("Outcome", "outcome"),
                ("Entry", "entry_price"),
                ("Target", "target_price"),
                ("Stop", "stop_price"),
            ),
        )
    elif primary_page == "System":
        diagnostics = data["diagnostics"]
        columns = st.columns(3)
        historical = runtime != "ONLINE"
        with columns[0]:
            details(
                "Runtime ownership",
                {
                    "State": runtime,
                    "Heartbeat age": human_age(data.get("heartbeat_age_seconds")),
                    "Status bridge": "AVAILABLE"
                    if diagnostics.get("bridge_exists")
                    else "UNAVAILABLE",
                },
            )
        with columns[1]:
            details(
                "MT5 capabilities",
                {
                    "Connection": diagnostics.get("mt5_connected"),
                    "Trading permission": diagnostics.get("trade_allowed"),
                    "Expert advisors": diagnostics.get("expert_advisors_allowed"),
                },
                note="STALE - last reported capabilities" if historical else "REAL - MT5 adapter",
            )
        with columns[2]:
            details(
                "Pipeline",
                {
                    "Recorder": diagnostics.get("recorder_state"),
                    "Learning worker": diagnostics.get("learning_worker_state"),
                    "Cockpit": "READ-ONLY",
                },
                note="STALE - last runtime state" if historical else "DERIVED - runtime telemetry",
            )
        details(
            "Instrument discovery",
            {
                "Symbol": status.get("symbol"),
                "Resolution": diagnostics.get("symbol_resolution_rationale"),
            },
            note="STALE" if historical else "REAL",
        )
        with st.expander("Process and local paths", expanded=False):
            details(
                "Local diagnostics",
                {
                    "Runtime PID": diagnostics.get("runtime_pid"),
                    "Bridge": diagnostics.get("status_path"),
                    "Model path": diagnostics.get("model_path"),
                },
            )
        warnings = [{"Type": "Warning", "Message": item} for item in diagnostics["warnings"]] + [
            {"Type": "Error", "Message": item} for item in diagnostics["errors"]
        ]
        table(warnings, (("Type", "Type"), ("Message", "Message")))


if primary_page == "Market":

    @st.fragment(run_every="2s")
    def render_market() -> None:
        render_market_page()

    render_market()
elif primary_page == "Operations":

    @st.fragment(run_every="2s")
    def render_operations() -> None:
        render_operations_page()

    render_operations()
elif primary_page == "Model Live":
    if _is_app_test():
        render_model_live_page(config)
    else:
        _render_model_live_fast(config)
        _render_model_live_secondary(config)
elif primary_page in {"Learning", "Experience", "System"}:
    render_workspace_page()
else:
    render_live_cockpit()
