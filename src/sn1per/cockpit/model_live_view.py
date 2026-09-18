"""Streamlit presentation for the bounded Model Live telemetry source."""

# The local SVG component intentionally keeps CSS/JS together as a self-contained document.
# ruff: noqa: E501

from __future__ import annotations

import html
import json
import logging
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import streamlit as st

from ..config import load_config
from ..telemetry import ModelLiveTelemetry, read_model_live
from ..telemetry.historical_memory import retrieve_pattern_memory
from ..telemetry.model_comparison import read_model_comparison
from ..telemetry.model_health import evaluate_model_health
from .design_system import PageHeader, SectionHeader
from .model_brain import brain_document, brain_payload, render_brain

_GROUPS = (
    "Trend",
    "Momentum",
    "VWAP",
    "Candle Structure",
    "Volatility",
    "Liquidity",
    "Microstructure",
    "Session Context",
)
_SIGNAL_NAMES = {
    "Trend": "Trend strength",
    "Momentum": "Momentum pressure",
    "VWAP": "VWAP pressure",
    "Candle Structure": "Candle structure",
    "Volatility": "Volatility state",
    "Liquidity": "Liquidity quality",
    "Microstructure": "Microstructure pressure",
    "Session Context": "Session context",
}
_LOGGER = logging.getLogger(__name__)


def model_live_path(config_path: str | Path) -> Path:
    return Path(load_config(config_path).storage.data_dir) / "model_live.json"


def render_model_live_page(config_path: str | Path, *, include_secondary: bool = True) -> None:
    """Render Model Live from one bounded read-model file only."""
    st.markdown(
        "<style>.ml-empty-panel{background:#0d1723;border:1px solid #23364d;"
        "border-radius:9px;padding:1rem;min-height:7rem;display:flex;"
        "flex-direction:column;gap:.35rem}.ml-empty-panel strong{color:#d8e5f2;"
        "font-size:1rem}.ml-empty-panel span{color:#7890aa;font-size:.78rem}"
        "@media (max-width:1500px){"
        ".sn-page-header{gap:.55rem}.sn-page-header-main{min-width:165px}"
        ".sn-header-meta{grid-template-columns:repeat(5,minmax(0,1fr));gap:.45rem}"
        ".sn-header-meta-item{font-size:.58rem}.sn-header-meta-item b{font-size:.68rem}"
        ".ml-context-card{padding:.55rem .45rem}.ml-context-state{font-size:.78rem}"
        ".ml-context-note{font-size:.58rem}.ml-empty-panel{background:#0d1723;"
        "border:1px solid #23364d;border-radius:9px;padding:1rem;min-height:7rem;"
        "display:flex;flex-direction:column;gap:.35rem}.ml-empty-panel strong{"
        "color:#d8e5f2;font-size:1rem}.ml-empty-panel span{color:#7890aa;font-size:.78rem}"
        "}</style>",
        unsafe_allow_html=True,
    )
    try:
        telemetry_path = model_live_path(config_path)
        # The fast fragment only needs the current cycle. History is loaded on
        # the slower diagnostics path, or when the operator is inspecting one.
        telemetry = read_model_live(
            telemetry_path,
            include_history=(
                True
                if include_secondary
                or st.session_state.get("model_live_selection", "LIVE") != "LIVE"
                else "summary"
            ),
        )
    except Exception:
        telemetry = None
    if telemetry is None:
        st.error("Model Live telemetry is unavailable.")
        return

    header = st.container()
    selected, selection, index, selection_ms, filter_ms = _select_prediction_compact(telemetry)
    explained = _completed_explanation_view(selected, telemetry_path, selection)
    lagged = explained.current_snapshot is not selected.current_snapshot
    with header:
        _render_header(selected, mode="LIVE" if selection == "LIVE" else "INSPECTING")
        _render_inspection_banner(selected, selection, index, selection_ms, filter_ms)
        detail = explained.current_snapshot
        st.caption(
            f"Context / graph: {'SELECTED' if selection != 'LIVE' else 'LAST COMPLETE' if lagged else 'CURRENT'} · "
            f"{detail.prediction_id[:18] if detail else 'awaiting first explanation'} · "
            f"{detail.timestamp_utc.strftime('%H:%M:%S UTC') if detail else ''}. "
            f"Output / action: {'selected' if selection != 'LIVE' else 'current'} cycle."
        )
        _render_context_strip_prototype(explained)
        _render_v2_architecture(explained)
    previous_selection = st.session_state.get("_model_live_displayed_selection", "LIVE")
    st.session_state["_model_live_displayed_selection"] = selection
    st.session_state["_model_live_displayed"] = selected
    if not include_secondary and selection != previous_selection:
        st.rerun(scope="app")
    left, right = st.columns((2.1, 1), gap="medium")
    with left:
        _render_activation_graph(explained, lagged=lagged)
    with right:
        with st.container(border=True):
            _render_output_panel(selected)
            _render_probability_history(selected)
    with st.expander("Prediction evidence / drivers / timeline", expanded=False):
        _render_output_evidence(selected)
        _render_top_drivers(selected)
        _render_probability_history(selected, details_only=True)
    _render_change_summary(telemetry, index)
    if include_secondary:
        _render_secondary_panels(selected, config_path)


def _completed_explanation_view(telemetry, path, selection):
    """Keep one explicitly identified completed explanation during async enrichment."""
    if selection != "LIVE":
        return telemetry
    snapshot = telemetry.current_snapshot
    scope = (str(path), snapshot.model_id if snapshot else None)
    state = st.session_state.get("_completed_explanation", {})
    if state.get("scope") != scope:
        state = {"scope": scope, "snapshot": None, "cycle": None, "checked": 0.0}

    def complete(item):
        return item is not None and (item.long_explanation or item.short_explanation)

    if complete(snapshot):
        state.update(snapshot=snapshot, cycle=telemetry.current_cycle)
    elif perf_counter() - state["checked"] >= 1.0:
        # Bounded companion history, at most once per second, including explanations
        # that completed after their cycle ceased to be the latest prediction.
        history = read_model_live(path, include_history=True).recent_history
        candidate = next(
            (
                entry
                for entry in reversed(history)
                if complete(entry.snapshot) and entry.snapshot.model_id == scope[1]
            ),
            None,
        )
        prior = state["cycle"]
        if candidate is not None and (
            prior is None
            or candidate.cycle is None
            or candidate.cycle.cycle_sequence >= prior.cycle_sequence
        ):
            state.update(snapshot=candidate.snapshot, cycle=candidate.cycle)
        state["checked"] = perf_counter()
    st.session_state["_completed_explanation"] = state
    if complete(snapshot) or state["snapshot"] is None:
        return telemetry
    return replace(
        telemetry,
        current_snapshot=state["snapshot"],
        current_cycle=state["cycle"],
        current_is_historical=True,
    )


def render_model_live_secondary_page(config_path: str | Path) -> None:
    """Render secondary diagnostics on a slower cadence using the same selection."""
    selected = st.session_state.get("_model_live_displayed")
    if selected is None:
        try:
            telemetry = read_model_live(model_live_path(config_path))
        except Exception:
            return
        selected = _session_selected_telemetry(telemetry)
    _render_secondary_panels(selected, config_path)


def _render_secondary_panels(telemetry: ModelLiveTelemetry, config_path: str | Path) -> None:
    with st.expander("Model context / memory / health / active vs candidate", expanded=False):
        health_report = None
        columns = st.columns((1, 1.3, 1))
        with columns[0], st.container(border=True):
            try:
                health_report = _render_detail_and_health(telemetry, config_path)
            except Exception:
                _LOGGER.exception("Optional model health panel unavailable")
                st.warning("Model Health: UNAVAILABLE")
        with columns[1], st.container(border=True):
            try:
                _render_historical_pattern_memory(telemetry, config_path)
            except Exception:
                _LOGGER.exception("Optional pattern memory panel unavailable")
                st.warning("Historical Pattern Memory: UNAVAILABLE")
        with columns[2], st.container(border=True):
            try:
                _render_active_candidate_comparison(telemetry, config_path, health_report)
            except Exception:
                _LOGGER.exception("Optional model comparison panel unavailable")
                st.warning("Active vs Candidate: UNAVAILABLE")


def _session_selected_telemetry(telemetry: ModelLiveTelemetry) -> ModelLiveTelemetry:
    selected = st.session_state.get("model_live_selection", "LIVE")
    if selected == "LIVE" or ":" not in selected:
        return telemetry
    prediction_id = selected.split(":", 1)[1]
    entry = next(
        (item for item in telemetry.recent_history if _entry_identity(item) == prediction_id), None
    )
    if entry is None:
        entry = st.session_state.get("_model_live_inspected_entry")
    if entry is None or _entry_identity(entry) != prediction_id:
        return replace(
            telemetry, current_snapshot=None, current_cycle=None, current_is_historical=True
        )
    return replace(
        telemetry,
        current_snapshot=entry.snapshot,
        current_cycle=entry.cycle,
        current_is_historical=True,
    )


def _select_prediction_compact(
    telemetry: ModelLiveTelemetry,
) -> tuple[ModelLiveTelemetry, str, int | None, float, float]:
    """Keep inspection controls in one collapsed prototype-style tool row."""
    started = perf_counter()
    if st.session_state.pop("model_live_return_requested", False):
        st.session_state["model_live_selection"] = "LIVE"
    with st.expander("Inspect prediction history", expanded=False):
        filter_started = perf_counter()
        history_filter = st.selectbox(
            "Prediction filter",
            ("ALL", "LONG", "SHORT", "NONE", "BLOCKED"),
            key="model_live_filter_compact",
        )
        window = st.selectbox(
            "History window",
            ("1 min", "5 min", "15 min", "Available"),
            key="model_live_window_compact",
        )
        entries = _history_view(telemetry.recent_history, history_filter, window)
        filter_ms = (perf_counter() - filter_started) * 1000
        keys = ("LIVE",) + tuple(
            f"{index}:{_entry_identity(entry)}"
            for index, entry in (
                (telemetry.recent_history.index(entry), entry) for entry in entries
            )
        )
        previous_key = st.session_state.get("model_live_selection", "LIVE")
        if previous_key != "LIVE":
            prediction_id = previous_key.split(":", 1)[-1]
            retained_key = next(
                (key for key in keys[1:] if key.split(":", 1)[1] == prediction_id), None
            )
            if retained_key is not None:
                st.session_state["model_live_selection"] = retained_key
            elif st.session_state.get("_model_live_inspected_entry") is not None:
                keys += (previous_key,)
            else:
                st.session_state["model_live_selection"] = "LIVE"
        selected_key = st.session_state.get("model_live_selection", "LIVE")
        if entries:
            _render_prediction_navigation(selected_key, tuple(keys[1:]))
        selected = st.selectbox(
            "Prediction inspection",
            keys,
            format_func=lambda value: (
                "LIVE · current prediction"
                if value == "LIVE"
                else _prediction_label(value, telemetry.recent_history)
            ),
            key="model_live_selection",
        )
        if selected != "LIVE":
            st.button(
                "Return to Live",
                key="model_live_return_to_live_compact",
                on_click=_request_return_to_live,
            )
    if selected == "LIVE":
        return telemetry, selected, None, (perf_counter() - started) * 1000, filter_ms
    prediction_id = selected.split(":", 1)[1]
    index = next(
        (
            i
            for i, item in enumerate(telemetry.recent_history)
            if _entry_identity(item) == prediction_id
        ),
        None,
    )
    entry = (
        telemetry.recent_history[index]
        if index is not None
        else st.session_state["_model_live_inspected_entry"]
    )
    st.session_state["_model_live_inspected_entry"] = entry
    inspected = replace(
        telemetry,
        current_snapshot=entry.snapshot,
        current_is_historical=True,
        current_cycle=entry.cycle,
    )
    return inspected, selected, index, (perf_counter() - started) * 1000, filter_ms


def _entry_identity(entry: Any) -> str:
    return entry.cycle.cycle_id if entry.cycle is not None else entry.prediction_id


def _prediction_label(value: str, entries: tuple[Any, ...]) -> str:
    prediction_id = value.split(":", 1)[1]
    entry = next((item for item in entries if _entry_identity(item) == prediction_id), None)
    if entry is None:
        entry = st.session_state.get("_model_live_inspected_entry")
    if entry is None:
        return "UNAVAILABLE"
    return f"HISTORICAL \u00b7 {entry.timestamp_utc.isoformat()} \u00b7 {_entry_identity(entry)}"


def _render_prediction_navigation(selected: str, keys: tuple[str, ...]) -> None:
    index = keys.index(selected) if selected in keys else len(keys)
    previous, next_item = st.columns(2)
    with previous:
        st.button(
            "Previous prediction",
            disabled=not keys or (selected != "LIVE" and index <= 0),
            key="model_live_previous",
            on_click=_navigate_prediction,
            args=(keys[-1] if index == len(keys) else keys[index - 1] if index > 0 else selected,),
        )
    with next_item:
        st.button(
            "Next prediction",
            disabled=index >= len(keys) - 1,
            key="model_live_next",
            on_click=_navigate_prediction,
            args=(keys[index + 1],) if 0 <= index < len(keys) - 1 else (selected,),
        )


def _navigate_prediction(value: str) -> None:
    st.session_state["model_live_selection"] = value


def _history_view(entries: tuple[Any, ...], history_filter: str, window: str) -> tuple[Any, ...]:
    if not entries:
        return ()
    latest = entries[-1].timestamp_utc
    durations = {
        "1 min": timedelta(minutes=1),
        "5 min": timedelta(minutes=5),
        "15 min": timedelta(minutes=15),
    }
    cutoff = latest - durations[window] if window in durations else None
    result = []
    for entry in entries:
        if cutoff is not None and entry.timestamp_utc < cutoff:
            continue
        marker = _event_marker(entry).upper()
        if history_filter != "ALL" and history_filter not in marker:
            continue
        result.append(entry)
    return tuple(result)


def _request_return_to_live() -> None:
    st.session_state["model_live_return_requested"] = True


def _render_inspection_banner(
    telemetry: ModelLiveTelemetry,
    selection: str,
    index: int | None,
    selection_ms: float,
    filter_ms: float = 0.0,
) -> None:
    mode = (
        ("LIVE" if not telemetry.current_is_historical else telemetry.runtime_status.value)
        if selection == "LIVE"
        else "INSPECTING"
    )
    selected_id = telemetry.current_snapshot.prediction_id if telemetry.current_snapshot else "n/a"
    st.markdown(
        f"<div class='ml-mode-banner'><strong>{mode}</strong>"
        f"<span>{'Current runtime prediction' if mode == 'LIVE' and not telemetry.current_is_historical else 'Stored historical prediction'}"
        f" · {html.escape(_compact(selected_id))}</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_change_summary(telemetry: ModelLiveTelemetry, index: int | None) -> None:
    if index is None or index <= 0 or index >= len(telemetry.recent_history):
        return
    current = telemetry.recent_history[index]
    previous = telemetry.recent_history[index - 1]
    delta_long = current.p_long - previous.p_long
    delta_short = current.p_short - previous.p_short
    delta_edge = current.directional_edge - previous.directional_edge
    current_drivers = {
        item.get("feature_name")
        for side in ("LONG", "SHORT")
        for item in current.top_drivers.get(side, ())
    }
    previous_drivers = {
        item.get("feature_name")
        for side in ("LONG", "SHORT")
        for item in previous.top_drivers.get(side, ())
    }
    driver_change = ", ".join(sorted((current_drivers ^ previous_drivers) - {None})) or "none"
    semantic_changes = sum(
        previous.semantic_states.get(name) != state
        for name, state in current.semantic_states.items()
    )
    increases, decreases = _contribution_change_summary(current.snapshot, previous.snapshot)
    group_changes = _group_change_summary(current.snapshot, previous.snapshot)
    SectionHeader("Change from previous prediction")
    st.markdown(
        f"<div class='ml-change-grid'><span>p_long <b>{delta_long:+.4f}</b></span>"
        f"<span>p_short <b>{delta_short:+.4f}</b></span>"
        f"<span>edge <b>{delta_edge:+.4f}</b></span>"
        f"<span>decision <b>{html.escape(previous.decision)} → {html.escape(current.decision)}</b></span>"
        f"<span>semantic groups <b>{semantic_changes}</b></span>"
        f"<span>top drivers <b>{html.escape(driver_change)}</b></span></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Largest contribution increases: {increases} · decreases: {decreases} · "
        f"semantic contribution changes: {group_changes}"
    )


def _contribution_change_summary(current: Any, previous: Any) -> tuple[str, str]:
    if current is None or previous is None:
        return "UNAVAILABLE", "UNAVAILABLE"
    deltas: list[tuple[float, str]] = []
    for side in ("LONG", "SHORT"):
        current_channel = current.long_explanation if side == "LONG" else current.short_explanation
        previous_channel = (
            previous.long_explanation if side == "LONG" else previous.short_explanation
        )
        names = {
            item.feature_name
            for channel in (current_channel, previous_channel)
            if channel is not None
            for item in channel.contributions
        }
        for name in names:
            delta = (_contribution_for(current_channel, name) or 0.0) - (
                _contribution_for(previous_channel, name) or 0.0
            )
            if delta:
                deltas.append((delta, f"{name} {delta:+.3f} {side}"))
    increases = (
        ", ".join(item[1] for item in sorted(deltas, key=lambda item: (-item[0], item[1]))[:2])
        or "none"
    )
    decreases = (
        ", ".join(item[1] for item in sorted(deltas, key=lambda item: (item[0], item[1]))[:2])
        or "none"
    )
    return increases, decreases


def _group_change_summary(current: Any, previous: Any) -> str:
    if current is None or previous is None:
        return "UNAVAILABLE"
    values: list[tuple[float, str]] = []
    for side in ("LONG", "SHORT"):
        current_groups = (
            current.grouped_long_contributions
            if side == "LONG"
            else current.grouped_short_contributions
        )
        previous_groups = (
            previous.grouped_long_contributions
            if side == "LONG"
            else previous.grouped_short_contributions
        )
        names = {item.semantic_group.value for item in (current_groups or ())} | {
            item.semantic_group.value for item in (previous_groups or ())
        }
        for name in names:
            current_value = _group_contribution(current_groups, name)
            previous_value = _group_contribution(previous_groups, name)
            delta = (current_value.signed_contribution if current_value else 0.0) - (
                previous_value.signed_contribution if previous_value else 0.0
            )
            if delta:
                values.append((delta, f"{name} {delta:+.3f} {side}"))
    return (
        ", ".join(item[1] for item in sorted(values, key=lambda item: (-abs(item[0]), item[1]))[:3])
        or "none"
    )


def _render_header(telemetry: ModelLiveTelemetry, *, mode: str = "LIVE") -> None:
    snapshot = telemetry.current_snapshot
    metadata = telemetry.model_metadata
    status = telemetry.runtime_status.value
    title = "Model Live View" if status == "ONLINE" else "Model Live View · Last prediction"
    model_id = snapshot.model_id if snapshot else metadata.get("model_id")
    maturity = snapshot.model_maturity if snapshot else metadata.get("maturity")
    schema = snapshot.feature_schema if snapshot else metadata.get("feature_schema")
    timestamp = snapshot.timestamp_utc.isoformat() if snapshot else None
    PageHeader(
        title,
        eyebrow="SN1PER / MODEL VIEW",
        subtitle="Internal model view in near-real time",
        state=status,
        metadata={
            "Model": _compact(model_id),
            "Maturity": _display(maturity),
            "Feature schema": _display(schema),
            "Last prediction": _display(timestamp),
            "Telemetry age": _age(telemetry.telemetry_age_seconds),
        },
    )
    if telemetry.current_is_historical and snapshot is None:
        st.warning(
            f"{status} · last known explanation is historical · telemetry age "
            f"{_age(telemetry.telemetry_age_seconds)}"
        )


def _render_context_strip_prototype(telemetry: ModelLiveTelemetry) -> None:
    """Render the compact context ribbon used by the approved cockpit prototype."""
    st.markdown(
        "<div class='ml-section-label'>Market context / semantic signals / session context</div>",
        unsafe_allow_html=True,
    )
    snapshot = telemetry.current_snapshot
    features = {item.name: item for item in snapshot.features} if snapshot else {}
    context = snapshot.market_context if snapshot else {}

    def value(name: str) -> object:
        return features[name].raw_value if name in features else None

    ema_spread = value("ema_20_50_spread")
    trend = context.get("trend_state")
    if trend is None and isinstance(ema_spread, (int, float)):
        trend = (
            "EMA20 > EMA50"
            if ema_spread > 0
            else "EMA20 < EMA50"
            if ema_spread < 0
            else "EMA20 = EMA50"
        )
    items = (
        (
            "REGIME",
            context.get("regime"),
            "Not provided by feature schema"
            if context.get("regime") is None
            else context.get("volatility_state"),
        ),
        ("TREND", trend, "DERIVED · EMA20 / EMA50" if features else None),
        (
            "VOLATILITY",
            value("realized_volatility_10"),
            context.get("volatility_state") or "DERIVED · 10 observations",
        ),
        (
            "LIQUIDITY / ACTIVITY",
            context.get("liquidity_activity_state")
            if context.get("liquidity_activity_state") is not None
            else value("tick_rate_10"),
            "DERIVED · ticks / second"
            if context.get("liquidity_activity_state") is None
            else value("tick_rate_10"),
        ),
        ("MOMENTUM", context.get("momentum_state") or value("momentum_5"), "5-period"),
        ("VWAP RELATION", _vwap_relation(context, value("price_to_vwap")), "price / VWAP"),
        ("SPREAD", value("spread"), "current"),
        ("RECENT RANGE", value("recent_range_10"), "10 observations"),
    )
    with st.container(border=True):
        columns = st.columns(len(items))
        for column, (label, current, note) in zip(columns, items):
            with column:
                st.markdown(
                    f"<div class='ml-context-card'><div class='ml-eyebrow'>{html.escape(label)}</div>"
                    f"<div class='ml-context-state'>{html.escape(_context_value(current))}</div>"
                    f"<div class='ml-context-note'>{html.escape(_context_value(note))}</div></div>",
                    unsafe_allow_html=True,
                )


def _context_value(value: object) -> str:
    if value is None or value == "":
        return "UNAVAILABLE"
    return _number(value) if isinstance(value, (int, float)) else str(value).upper()


def _vwap_relation(context: dict[str, object], price_to_vwap: object) -> object:
    relation = context.get("vwap_relation")
    if isinstance(relation, str):
        return relation
    try:
        value = float(price_to_vwap)
    except (TypeError, ValueError):
        return None
    return "ABOVE" if value > 0 else "BELOW" if value < 0 else "AT VWAP"


def _activation_graph_payload(
    telemetry: ModelLiveTelemetry, *, top_n: int = 8
) -> dict[str, object]:
    return brain_payload(telemetry, top_n=top_n)


def _render_v2_architecture(telemetry: ModelLiveTelemetry) -> None:
    """Show the V2 ownership boundary before the generic explanation graph."""
    snapshot = telemetry.current_snapshot
    details = snapshot.intelligence_v2 if snapshot is not None else None
    if not isinstance(details, dict):
        return
    confidence_groups = (
        "Volume",
        "Liquidity",
        "Candle Structure",
        "Market Structure",
        "Microstructure",
        "Volatility",
        "Session Context",
    )
    directional_groups = ("Trend", "Momentum", "VWAP", "Directional Price Structure")
    directional_side = str(details.get("directional_side", "UNCERTAIN"))
    confidence_band = str(details.get("confidence_band", "UNAVAILABLE"))
    opportunity_state = str(details.get("opportunity_state", "UNAVAILABLE"))
    model_signal = str(details.get("model_signal", "NONE"))
    st.markdown(
        "<div class='ml-section-label'>Intelligence V2 architecture</div>"
        "<style>.ml-v2-architecture{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin:8px 0 12px}"
        ".ml-v2-branch,.ml-v2-final{border:1px solid #2a4051;border-radius:8px;padding:10px;background:#101d2a}"
        ".ml-v2-branch h4,.ml-v2-final h4{margin:0 0 7px;color:#dbe9f4;font-size:.72rem;letter-spacing:.08em}"
        ".ml-v2-branch p,.ml-v2-final p{margin:3px 0;color:#9eb2c3;font-size:.68rem;line-height:1.4}"
        ".ml-v2-branch strong,.ml-v2-final strong{color:#42b9ff}.ml-v2-final{border-color:#43d5a0}"
        "</style>"
        f"<div class='ml-v2-architecture'><div class='ml-v2-branch'><h4>DIRECTIONAL BRAIN</h4>"
        f"<p>{html.escape(' · '.join(directional_groups))}</p><p><strong>{html.escape(directional_side)}</strong> · edge {html.escape(_number(details.get('directional_edge')))}</p>"
        "</div><div class='ml-v2-branch'><h4>CONFIDENCE BRAIN</h4>"
        f"<p>{html.escape(' · '.join(confidence_groups))}</p><p><strong>{html.escape(confidence_band)}</strong> · setup {html.escape(_number(details.get('setup_confidence')))}</p>"
        "</div><div class='ml-v2-final'><h4>FUSION → STRATEGY → EXECUTION</h4>"
        f"<p>Opportunity quality <strong>{html.escape(_number(details.get('opportunity_quality')))}</strong> · {html.escape(opportunity_state)}</p>"
        f"<p>Model signal <strong>{html.escape(model_signal)}</strong> · Strategy remains action authority</p></div></div>",
        unsafe_allow_html=True,
    )


def _render_activation_graph(telemetry: ModelLiveTelemetry, *, lagged: bool = False) -> None:
    st.markdown(
        "<div class='ml-section-label'>Model brain / activation graph</div>",
        unsafe_allow_html=True,
    )
    payload = _activation_graph_payload(telemetry)
    options = ("CLEAR",) + tuple(node["id"] for node in payload["nodes"])
    if st.session_state.get("model_live_graph_selection", "CLEAR") not in options:
        st.session_state["model_live_graph_selection"] = "CLEAR"
    with st.expander("Inspect graph drivers", expanded=False):
        selected_id = st.selectbox(
            "Inspect graph node",
            options,
            format_func=lambda value: (
                "Clear selection" if value == "CLEAR" else _graph_node_label(payload, value)
            ),
            key="model_live_graph_selection",
        )
        st.button(
            "Clear graph selection",
            key="model_live_clear_selection",
            on_click=_clear_graph_selection,
        )
    payload["selected_id"] = None if selected_id == "CLEAR" else selected_id
    payload["mode"] = (
        "INSPECTING" if st.session_state.get("model_live_selection", "LIVE") != "LIVE" else "LIVE"
    )
    if lagged:
        payload["mode"] = "LAST COMPLETE"
    st.session_state["model_live_graph_payload"] = {"edges": payload.get("edges", ())}
    render_brain(payload)
    _render_graph_selection_details(telemetry.current_snapshot, selected_id)


def _clear_graph_selection() -> None:
    st.session_state["model_live_graph_selection"] = "CLEAR"


def _graph_node_label(payload: dict[str, object], node_id: str) -> str:
    for node in payload.get("nodes", ()):
        if node.get("id") == node_id:
            return f"{node.get('kind', 'node').upper()} · {node.get('label', node_id)}"
    return node_id


def _render_graph_selection_details(snapshot: Any, selected_id: str) -> None:
    if snapshot is None or selected_id == "CLEAR":
        return
    rows: list[dict[str, object]] = []
    features = {item.name: item for item in snapshot.features}
    if selected_id.startswith("input:"):
        name = selected_id.split(":", 1)[1]
        feature = features.get(name)
        long = _contribution_for(snapshot.long_explanation, name)
        short = _contribution_for(snapshot.short_explanation, name)
        rows = [
            {
                "Selection": name,
                "Raw value": feature.raw_value if feature else None,
                "Transformed value": feature.transformed_value if feature else None,
                "LONG contribution": long,
                "SHORT contribution": short,
                "Absolute importance": max(abs(long or 0.0), abs(short or 0.0)),
            }
        ]
    elif selected_id.startswith(("group:", "core:")):
        group = selected_id.split(":", 1)[1]
        long = _group_contribution(snapshot.grouped_long_contributions, group)
        short = _group_contribution(snapshot.grouped_short_contributions, group)
        rows = [
            {
                "Selection": group,
                "LONG contribution": long.signed_contribution if long else None,
                "SHORT contribution": short.signed_contribution if short else None,
                "LONG share": long.share_of_total_absolute if long else None,
                "SHORT share": short.share_of_total_absolute if short else None,
                "Dominant features": ", ".join(
                    item.feature_name for item in (long.dominant_features if long else ())
                )
                or "UNAVAILABLE",
            }
        ]
    elif selected_id.startswith("output:"):
        channel = (
            snapshot.long_explanation
            if "p_long" in selected_id or ":LONG" in selected_id
            else snapshot.short_explanation
        )
        value = {
            "output:LONG": snapshot.p_long,
            "output:SHORT": snapshot.p_short,
            "output:p_long": snapshot.p_long,
            "output:p_short": snapshot.p_short,
            "output:edge": snapshot.directional_edge,
            "output:decision": snapshot.final_decision.value,
        }.get(selected_id)
        rows = [
            {
                "Selection": selected_id.split(":", 1)[1],
                "Probability/value": value,
                "Raw margin": channel.raw_margin if channel else None,
                "Bias/base": channel.base_contribution if channel else None,
                "Decision": snapshot.final_decision.value,
            }
        ]
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)


def _contribution_for(channel: Any, feature_name: str) -> float | None:
    if channel is None:
        return None
    for item in channel.contributions:
        if item.feature_name == feature_name:
            return item.contribution
    return None


def _group_contribution(groups: Any, name: str) -> Any:
    return next((item for item in groups or () if item.semantic_group.value == name), None)


def _graph_document(payload: dict[str, object]) -> str:
    return brain_document(payload)


def _render_output_panel(telemetry: ModelLiveTelemetry) -> None:
    snapshot = telemetry.current_snapshot
    st.markdown("<div class='ml-section-label'>Output & decision</div>", unsafe_allow_html=True)
    if snapshot is None:
        st.info("No prediction has been published yet.")
        return
    label = "FINAL ACTION (STALE)" if telemetry.current_is_historical else "FINAL ACTION"
    st.markdown(
        _probability_gauges(snapshot.p_long, snapshot.p_short, snapshot.directional_edge),
        unsafe_allow_html=True,
    )
    cycle = telemetry.current_cycle
    model_signal = cycle.model_signal.value if cycle else snapshot.final_decision.value
    decision = cycle.final_action if cycle else "UNAVAILABLE"
    execution = cycle.execution_status if cycle and cycle.execution_status else "UNAVAILABLE"
    execution_mode = cycle.execution_mode if cycle and cycle.execution_mode else "UNAVAILABLE"
    action_tone = (
        "blocked"
        if "BLOCKED" in decision
        else "short"
        if "SHORT" in decision
        else "long"
        if "LONG" in decision
        else "neutral"
    )
    st.markdown(
        "<style>.ml-action-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:8px 0}.ml-action-grid>div,.ml-final-action{border:1px solid #2a4051;border-radius:8px;padding:12px;background:#101d2a}.ml-action-grid small,.ml-final-action small{display:block;color:#819bad;font-size:10px;letter-spacing:1px;margin-bottom:8px}.ml-action-grid strong{font-size:16px;color:#dbe9f4}.ml-final-action strong{font-size:22px;letter-spacing:.5px}.ml-final-action.long{color:#43d5a0}.ml-final-action.short{color:#ff7a8a}.ml-final-action.blocked{color:#edb862}.ml-final-action.neutral{color:#b9cbd9}</style>"
        f"<div class='ml-final-action {action_tone}'><small>{html.escape(label)}</small><strong>{html.escape(decision.replace('_', ' '))}</strong></div>"
        f"<div class='ml-action-grid'><div><small>MODEL SIGNAL</small><strong>{html.escape(model_signal)}</strong></div>"
        f"<div><small>EXECUTION STATE</small><strong>{html.escape(execution.replace('_', ' '))}</strong></div></div>"
        f"<div class='ml-edge-strip'>EXECUTION MODE <strong>{html.escape(execution_mode.replace('_', ' '))}</strong></div>",
        unsafe_allow_html=True,
    )


def _render_output_evidence(telemetry: ModelLiveTelemetry) -> None:
    snapshot = telemetry.current_snapshot
    if snapshot is None:
        return
    cycle = telemetry.current_cycle
    execution = cycle.execution_status if cycle else "UNAVAILABLE"
    raw_cols = st.columns(3)
    for column, name, value in zip(
        raw_cols,
        ("P_LONG", "P_SHORT", "EDGE"),
        (snapshot.p_long, snapshot.p_short, snapshot.directional_edge),
    ):
        with column:
            st.metric(name, _number(value))
    evidence = {
        "Prediction": snapshot.prediction_id,
        "Cycle": cycle.cycle_id if cycle else "UNAVAILABLE",
        "Sequence": cycle.cycle_sequence if cycle else "UNAVAILABLE",
        "Strategy eligible": cycle.strategy_eligible if cycle else "UNAVAILABLE",
        "Block reason": cycle.block_reason or "NONE" if cycle else "UNAVAILABLE",
        "Attempted": cycle.execution_attempted if cycle else "UNAVAILABLE",
        "Execution result": execution,
        "Execution mode": cycle.execution_mode if cycle else None,
        "Order": cycle.order_id if cycle else None,
        "Deal": cycle.deal_id if cycle else None,
    }
    if isinstance(snapshot.intelligence_v2, dict):
        details = snapshot.intelligence_v2
        evidence.update(
            {
                "Intelligence version": details.get("intelligence_version"),
                "Directional model": details.get("directional_model_id"),
                "Confidence model": details.get("confidence_model_id"),
                "Directional side": details.get("directional_side"),
                "Setup confidence": details.get("setup_confidence"),
                "Opportunity quality": details.get("opportunity_quality"),
                "Confidence band": details.get("confidence_band"),
                "Opportunity state": details.get("opportunity_state"),
                "p_long_core": details.get("p_long_core"),
                "p_short_core": details.get("p_short_core"),
            }
        )
    st.dataframe(
        [{"Field": key, "Value": _display(value)} for key, value in evidence.items()],
        hide_index=True,
        width="stretch",
    )


def _probability_gauges(p_long: float, p_short: float, edge: float) -> str:
    def gauge(label: str, value: float, color: str) -> str:
        percent = max(0.0, min(1.0, value)) * 180.0
        return (
            f"<div class='ml-gauge'><div class='ml-gauge-label' style='color:{color}'>{label}</div>"
            f"<div class='ml-gauge-arc' style='background:conic-gradient(from 270deg, {color} 0deg {percent:.1f}deg, #2a3a4d {percent:.1f}deg 180deg, transparent 180deg)'>"
            f"<div class='ml-gauge-hole'>{value:.0%}</div></div><div class='ml-gauge-scale'><span>0%</span><span>100%</span></div></div>"
        )

    return (
        "<style>.ml-gauges{display:grid;grid-template-columns:1fr 1fr;gap:.7rem;"
        "padding:.2rem 0 .7rem}.ml-gauge{text-align:center}.ml-gauge-label{font-size:.65rem;"
        "letter-spacing:.1em}.ml-gauge-arc{width:108px;height:54px;margin:.35rem auto 0;"
        "border-radius:108px 108px 0 0;position:relative;overflow:hidden}.ml-gauge-hole{"
        "position:absolute;left:8px;right:8px;top:8px;height:46px;border-radius:90px 90px 0 0;"
        "background:#0d1723;color:#d8e5f2;font-size:1.15rem;font-weight:750;padding-top:1.1rem}"
        ".ml-gauge-scale{display:flex;justify-content:space-between;color:#7890aa;font-size:.58rem}"
        ".ml-edge-strip{border:1px solid #23364d;border-radius:7px;padding:.55rem .7rem;"
        "margin-bottom:.7rem;color:#7890aa;font-size:.65rem;text-align:center;letter-spacing:.04em}"
        ".ml-edge-strip strong{color:#42b9ff;font-size:1.1rem;margin:0 .35rem}</style>"
        f"<div class='ml-gauges'>{gauge('P_LONG', p_long, '#39d98a')}"
        f"{gauge('P_SHORT', p_short, '#ff6b7a')}</div>"
        f"<div class='ml-edge-strip'>EDGE (LONG - SHORT)<strong>{edge:+.4f}</strong></div>"
    )


def _render_top_drivers(telemetry: ModelLiveTelemetry) -> None:
    snapshot = telemetry.current_snapshot
    st.markdown(
        "<div class='ml-section-label'>Top drivers / raw-margin space</div>", unsafe_allow_html=True
    )
    if snapshot is None:
        st.markdown("<div class='ml-empty'>n/a</div>", unsafe_allow_html=True)
        return
    long_rows = _driver_rows(snapshot.long_explanation)
    short_rows = _driver_rows(snapshot.short_explanation)
    left, right = st.columns(2)
    with left:
        st.markdown("**TOP LONG DRIVERS**")
        _driver_table(long_rows)
    with right:
        st.markdown("**TOP SHORT DRIVERS**")
        _driver_table(short_rows)
    with st.expander("Expand driver detail", expanded=False):
        st.dataframe(
            _driver_detail_rows(snapshot),
            width="stretch",
            hide_index=True,
        )


def _driver_detail_rows(snapshot: Any) -> list[dict[str, object]]:
    features = {item.name: item for item in snapshot.features}
    names = sorted(
        {
            item.feature_name
            for channel in (snapshot.long_explanation, snapshot.short_explanation)
            if channel is not None
            for item in channel.contributions
        }
    )
    return [
        {
            "Feature": name,
            "Semantic group": features[name].semantic_group.value
            if name in features
            else "UNAVAILABLE",
            "Raw value": features[name].raw_value if name in features else None,
            "Transformed value": features[name].transformed_value if name in features else None,
            "LONG contribution": _contribution_for(snapshot.long_explanation, name),
            "SHORT contribution": _contribution_for(snapshot.short_explanation, name),
            "Absolute importance": max(
                abs(_contribution_for(snapshot.long_explanation, name) or 0.0),
                abs(_contribution_for(snapshot.short_explanation, name) or 0.0),
            ),
        }
        for name in names
    ]


def _render_probability_history(
    telemetry: ModelLiveTelemetry, *, details_only: bool = False
) -> None:
    st.markdown(
        "<div class='ml-section-label'>Bounded probability history</div>", unsafe_allow_html=True
    )
    visible_entries = _history_view(
        telemetry.recent_history,
        st.session_state.get("model_live_filter_compact", "ALL"),
        st.session_state.get("model_live_window_compact", "Available"),
    )
    history = tuple(
        item
        for item in telemetry.recent_probability_history
        if any(item.prediction_id == entry.prediction_id for entry in visible_entries)
    )
    if not history:
        st.markdown(
            "<div class='ml-empty'>No recent probability telemetry.</div>", unsafe_allow_html=True
        )
        return
    if not details_only:
        st.iframe(_probability_chart_document(history), height=150)
        return
    with st.container():
        st.dataframe(
            [
                {
                    "Timestamp": item.timestamp_utc.isoformat(),
                    "Prediction": _compact(item.prediction_id),
                    "p_long": item.p_long,
                    "p_short": item.p_short,
                    "Edge": item.directional_edge,
                    "Decision": entry.decision,
                    "Regime": _display(entry.regime),
                    "Marker": _event_marker(entry),
                }
                for item, entry in zip(history[-10:], visible_entries[-10:])
            ],
            width="stretch",
            hide_index=True,
            height=180,
        )


def _probability_chart_document(history: tuple[Any, ...]) -> str:
    width, height = 640, 148
    count = max(len(history) - 1, 1)

    def points(values: list[float], *, minimum: float = 0.0, maximum: float = 1.0) -> str:
        span = max(maximum - minimum, 1e-9)
        return " ".join(
            f"{24 + index * (width - 48) / count:.1f},"
            f"{height - 28 - (max(minimum, min(maximum, value)) - minimum) / span * (height - 52):.1f}"
            for index, value in enumerate(values)
        )

    long_points = points([item.p_long for item in history])
    short_points = points([item.p_short for item in history])
    return f'''<style>
html,body{{margin:0;background:#0d1723;color:#d8e5f2;font-family:Arial,sans-serif;overflow:hidden}}
#chart{{height:{height}px;border:1px solid #23364d;border-radius:8px;background:#0d1723}}
svg{{width:100%;height:100%}} .grid{{stroke:#23364d;stroke-width:1;opacity:.7}}
.long{{stroke:#39d98a}} .short{{stroke:#ff6b7a}} .edge{{stroke:#42b9ff}}
polyline{{fill:none;stroke-width:2}} text{{fill:#7890aa;font-size:10px}}
</style><div id="chart"><svg viewBox="0 0 {width} {height}" role="img" aria-label="Probability history">
<line class="grid" x1="24" y1="24" x2="{width - 24}" y2="24"/><line class="grid" x1="24" y1="72" x2="{width - 24}" y2="72"/><line class="grid" x1="24" y1="120" x2="{width - 24}" y2="120"/>
<polyline class="long" points="{long_points}"/><polyline class="short" points="{short_points}"/>
<text x="28" y="18">P_LONG</text><text x="85" y="18">P_SHORT</text>
<circle cx="22" cy="15" r="3" fill="#39d98a"/><circle cx="79" cy="15" r="3" fill="#ff6b7a"/>
<text x="{width - 45}" y="24">1.0</text><text x="{width - 45}" y="72">0.5</text><text x="{width - 45}" y="120">0.0</text>
</svg></div>'''


def _event_marker(entry: Any) -> str:
    decision = entry.decision
    marker = entry.execution_marker or {}
    execution = marker.get("status") or marker.get("result")
    if execution:
        return f"{decision} · {execution}"
    return decision


def _render_detail_and_health(telemetry: ModelLiveTelemetry, config_path: str | Path) -> Any:
    snapshot = telemetry.current_snapshot
    st.markdown("<div class='ml-section-label'>Model health</div>", unsafe_allow_html=True)
    report = evaluate_model_health(
        load_config(config_path).storage.data_dir,
        snapshot,
        telemetry_age_seconds=telemetry.telemetry_age_seconds,
        as_of_utc=snapshot.timestamp_utc if telemetry.current_is_historical and snapshot else None,
        recent_explanation_coverage=_recent_explanation_coverage(telemetry),
    )
    st.metric("Overall state", report.state)
    scope = "HISTORICAL PREDICTION" if telemetry.current_is_historical else "CURRENT ACTIVE MODEL"
    st.caption(f"{scope} \u00b7 {report.real_sample_count} REAL samples")
    health = telemetry.health_context
    with st.expander("Health metrics and diagnostics"):
        st.caption("Reasons: " + ", ".join(report.reasons))
        st.json(snapshot.to_dict() if snapshot else {"status": "UNAVAILABLE"})
        st.dataframe(
            [
                {"Metric": "Liveness", "Value": telemetry.runtime_status.value},
                {"Metric": "Telemetry age", "Value": _age(telemetry.telemetry_age_seconds)},
                {"Metric": "Feature drift", "Value": _top_drift(report)},
                {"Metric": "Semantic drift", "Value": _top_group_drift(report)},
                {"Metric": "Model age", "Value": report.reference.get("model_age", "UNAVAILABLE")},
                {"Metric": "Probability behavior", "Value": _probability_summary(report)},
                {"Metric": "Explanation coverage", "Value": _rate(report.explanation_coverage)},
                {"Metric": "Brier / calibration gap", "Value": _calibration_summary(report)},
                {"Metric": "Health read latency", "Value": f"{report.read_latency_ms:.2f} ms"},
                {"Metric": "Health index storage", "Value": f"{report.storage_bytes} bytes"},
                {"Metric": "Explanation", "Value": _explanation_status(snapshot)},
                {"Metric": "Reconstruction", "Value": _reconstruction_status(snapshot)},
                {
                    "Metric": "Schema compatibility",
                    "Value": _display(health.get("schema_compatible")),
                },
                {"Metric": "Recent predictions", "Value": str(len(telemetry.recent_history))},
                {
                    "Metric": "History utilization",
                    "Value": f"{len(telemetry.recent_history)}/{telemetry.history_limit}",
                },
                {"Metric": "Health context", "Value": json.dumps(health, sort_keys=True)},
            ],
            width="stretch",
            hide_index=True,
        )
    return report


def _top_drift(report: Any) -> str:
    values = sorted(
        ((name, float(item.get("score", 0.0))) for name, item in report.feature_drift.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return ", ".join(f"{name} {score:.2f}" for name, score in values[:3]) or "UNAVAILABLE"


def _top_group_drift(report: Any) -> str:
    values = sorted(
        ((name, score) for name, score in report.semantic_group_drift.items() if score is not None),
        key=lambda item: (-float(item[1]), item[0]),
    )
    return ", ".join(f"{name} {float(score):.2f}" for name, score in values[:3]) or "UNAVAILABLE"


def _probability_summary(report: Any) -> str:
    health = report.probability_health
    flags = [
        name.upper()
        for name in ("directional_collapse", "probability_compression", "probability_saturation")
        if health.get(name)
    ]
    return ", ".join(flags) if flags else "NORMAL"


def _calibration_summary(report: Any) -> str:
    calibration = report.calibration
    if not calibration.get("sample_count"):
        return "UNAVAILABLE"
    return f"{float(calibration['brier_score']):.4f} / {float(calibration['calibration_gap']):.4f}"


def _recent_explanation_coverage(telemetry: ModelLiveTelemetry) -> float | None:
    entries = telemetry.recent_history
    if not entries:
        return None
    available = sum(
        entry.snapshot is not None
        and entry.snapshot.long_explanation is not None
        and entry.snapshot.short_explanation is not None
        for entry in entries
    )
    return available / len(entries)


def _learning_status(path: str | Path) -> str | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        learning = payload.get("learning") if isinstance(payload, dict) else None
        value = learning.get("state") if isinstance(learning, dict) else None
        return str(value) if value is not None else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def _render_active_candidate_comparison(
    telemetry: ModelLiveTelemetry, config_path: str | Path, active_health: Any
) -> None:
    SectionHeader("Active vs Candidate")
    config = load_config(config_path)
    comparison = read_model_comparison(
        Path("models"),
        promotion_threshold=config.learning.minimum_score_improvement,
        learning_status=_learning_status(config.storage.status_file),
    )
    st.caption("Current registry \u00b7 read-only \u00b7 candidate drivers UNAVAILABLE")
    if comparison.candidate.model_id is None:
        st.info("NO CANDIDATE · ACTIVE model remains the only authoritative model.")
        return
    result = comparison.comparison
    st.markdown(
        f"**ACTIVE** {_compact(comparison.active.model_id)}  \n**CANDIDATE** {_compact(comparison.candidate.model_id)}"
    )
    st.caption(f"Decision: {result.decision} \u00b7 {result.reason}")
    with st.expander("Model comparison evidence"):
        sides = (comparison.active, comparison.candidate)
        st.dataframe(
            [
                {
                    "": side.role,
                    "Model": _display(side.model_id),
                    "Maturity": _display(side.maturity),
                    "Schema": _display(side.feature_schema),
                    "Status": _display(side.training_status),
                    "REAL samples": _display(side.real_sample_count),
                    "Domain": _display(side.evaluation_domain),
                    "Health": active_health.state
                    if side.role == "ACTIVE"
                    and active_health is not None
                    and telemetry.current_snapshot is not None
                    and side.model_id == telemetry.current_snapshot.model_id
                    else "UNAVAILABLE",
                }
                for side in sides
            ],
            width="stretch",
            hide_index=True,
        )
        result = comparison.comparison
        result_rows = [
            {"Metric": "ACTIVE score", "Value": _display(result.active_score)},
            {"Metric": "CANDIDATE score", "Value": _display(result.candidate_score)},
            {"Metric": "Improvement", "Value": _display(result.improvement)},
            {"Metric": "Promotion gate", "Value": _display(result.promotion_threshold)},
            {
                "Metric": "Evaluation compatibility",
                "Value": _display(result.evaluation_domains_compatible),
            },
            {"Metric": "Decision", "Value": result.decision},
            {"Metric": "Reason", "Value": result.reason},
            {
                "Metric": "Candidate LONG/SHORT drivers",
                "Value": "UNAVAILABLE · no candidate live explanation",
            },
        ]
        st.dataframe(result_rows, width="stretch", hide_index=True)
        if result.reason == "EVALUATION_DOMAIN_MISMATCH":
            st.warning("EVALUATION_DOMAIN_MISMATCH · scores are not directly comparable.")


def _render_historical_pattern_memory(
    telemetry: ModelLiveTelemetry, config_path: str | Path
) -> None:
    """Render advisory REAL memory without making it part of model output."""
    SectionHeader("Historical Pattern Memory")
    report = retrieve_pattern_memory(
        load_config(config_path).storage.data_dir,
        telemetry.current_snapshot,
    )
    st.caption(f"REAL evidence \u00b7 {report.state} \u00b7 rates are historical outcomes")
    if report.state == "UNAVAILABLE":
        st.info("Historical pattern memory is unavailable.")
        return
    cols = st.columns(4)
    values = (
        ("Cases", report.comparable_cases),
        ("LONG TP%", _rate(report.long_success_rate)),
        ("SHORT TP%", _rate(report.short_success_rate)),
        ("Outcomes", report.finalized_outcomes),
    )
    for column, (label, value) in zip(cols, values):
        with column:
            st.metric(label, value)
    if report.state in {"LOW_COVERAGE", "INSUFFICIENT_HISTORY"}:
        st.warning(f"{report.state} · historical rates are not model probabilities.")
    with st.expander("Comparable historical cases"):
        st.caption(
            f"Retrieval {report.retrieval_ms:.2f} ms \u00b7 index update {report.index_update_ms:.2f} ms"
        )
        if report.top_cases:
            st.dataframe(
                [
                    {
                        "Timestamp": item.timestamp_utc,
                        "Session": _compact(item.session_id),
                        "Similarity": f"{item.similarity:.4f}",
                        "Decision": item.decision,
                        "LONG outcome": item.outcome_long or "UNAVAILABLE",
                        "SHORT outcome": item.outcome_short or "UNAVAILABLE",
                        "Matching context": ", ".join(item.dominant_context) or "UNAVAILABLE",
                    }
                    for item in report.top_cases
                ],
                width="stretch",
                hide_index=True,
            )


def _rate(value: float | None) -> str:
    return "UNAVAILABLE" if value is None else f"{value:.1%}"


def _driver_rows(channel: Any) -> list[dict[str, object]]:
    if channel is None:
        return []
    return [
        {
            "Feature": item.feature_name,
            "Group": item.semantic_group.value,
            "Contribution (log-odds)": item.contribution,
            "Direction": "SUPPORTS"
            if (item.contribution or 0) > 0
            else "OPPOSES"
            if (item.contribution or 0) < 0
            else "NEUTRAL",
        }
        for item in (*channel.top_positive_drivers, *channel.top_negative_drivers)
    ]


def _driver_table(rows: list[dict[str, object]]) -> None:
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True, height=190)
    else:
        st.markdown("<div class='ml-empty'>n/a</div>", unsafe_allow_html=True)


def _explanation_status(snapshot: Any) -> str:
    if snapshot is None:
        return "UNAVAILABLE"
    sides = (
        snapshot.long_explanation is not None,
        snapshot.short_explanation is not None,
    )
    return "BOTH" if all(sides) else "PARTIAL" if any(sides) else "UNAVAILABLE"


def _reconstruction_status(snapshot: Any) -> str:
    if snapshot is None:
        return "UNAVAILABLE"
    channels = (snapshot.long_explanation, snapshot.short_explanation)
    available = [channel for channel in channels if channel is not None]
    if not available:
        return "UNAVAILABLE"
    complete = all(
        channel.raw_margin is not None
        and channel.reconstructed_raw_margin is not None
        and channel.probability is not None
        for channel in available
    )
    return "OK" if complete else "PARTIAL"


def _display(value: object) -> str:
    return "n/a" if value is None or value == "" else str(value)


def _compact(value: object) -> str:
    text = _display(value)
    return text if len(text) <= 20 else f"{text[:9]}…{text[-7:]}"


def _number(value: object) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _age(seconds: object) -> str:
    if seconds is None:
        return "n/a"
    try:
        return f"{max(0.0, float(seconds)):.1f}s"
    except (TypeError, ValueError):
        return "n/a"
