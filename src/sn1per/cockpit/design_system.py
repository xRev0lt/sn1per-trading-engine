"""Reusable visual primitives for the read-only Sn1per cockpit."""

# CSS is intentionally kept as a self-contained token stylesheet.
# ruff: noqa: E501

from __future__ import annotations

import html
from contextlib import contextmanager
from enum import StrEnum
from typing import Iterator, Mapping

import streamlit as st


class UXState(StrEnum):
    ONLINE = "ONLINE"
    OFFLINE = "OFFLINE"
    READY = "READY"
    RUNNING = "RUNNING"
    STARTING = "STARTING"
    BLOCKED = "BLOCKED"
    REAL = "REAL"
    DERIVED = "DERIVED"
    STALE = "STALE"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    ERROR = "ERROR"


_STATE_DESCRIPTIONS = {
    UXState.ONLINE: "live telemetry",
    UXState.OFFLINE: "runtime unavailable",
    UXState.READY: "ready for operation",
    UXState.RUNNING: "operation in progress",
    UXState.STARTING: "initializing",
    UXState.BLOCKED: "held by a guard",
    UXState.REAL: "authoritative source",
    UXState.DERIVED: "derived telemetry",
    UXState.STALE: "last known value",
    UXState.DEGRADED: "reduced service",
    UXState.UNAVAILABLE: "not available",
    UXState.INSUFFICIENT_HISTORY: "more history required",
    UXState.ERROR: "requires attention",
}


DESIGN_SYSTEM_CSS = r"""
:root {
  --sn-bg: #080d13;
  --sn-surface: #101923;
  --sn-surface-raised: #142131;
  --sn-surface-subtle: #0d1723;
  --sn-border: #223142;
  --sn-border-strong: #304862;
  --sn-text: #e8eef5;
  --sn-text-secondary: #b2c0cf;
  --sn-text-muted: #8da0b5;
  --sn-accent-blue: #62b0ff;
  --sn-accent-cyan: #55d6e8;
  --sn-success: #39d98a;
  --sn-danger: #ff6b7a;
  --sn-warning: #f3c969;
  --sn-intelligence: #a98bff;
  --sn-disabled: #5f7184;
  --sn-space-1: .25rem;
  --sn-space-2: .5rem;
  --sn-space-3: .75rem;
  --sn-space-4: 1rem;
  --sn-space-5: 1.5rem;
  --sn-space-6: 2rem;
  --sn-radius-sm: 6px;
  --sn-radius-md: 9px;
  --sn-radius-lg: 12px;
  --sn-border-width: 1px;
  --sn-card-padding: 1rem 1.05rem;
  --sn-section-gap: 1.1rem;
  --sn-shadow-panel: 0 8px 24px #0000001f;
  --sn-glow-success: 0 0 12px #39d98a33;
  --sn-glow-intelligence: 0 0 12px #a98bff33;
  --sn-text-xs: .64rem;
  --sn-text-sm: .72rem;
  --sn-text-md: .85rem;
  --sn-text-lg: 1rem;
  --sn-text-xl: 1.35rem;
  --sn-icon-sm: 1rem;
  --sn-icon-md: 1.25rem;
  --sn-icon-lg: 1.5rem;
}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap:.6rem; }
[data-testid="stMainBlockContainer"]:has(.ml-mode-banner) [data-testid="stVerticalBlock"] { gap:.4rem; }
.stApp { font-family: "Segoe UI", sans-serif; background: var(--sn-bg); color: var(--sn-text); }
[data-testid="stHeader"], #MainMenu, footer { visibility: hidden; height: 0; }
/* Streamlit mounts the native reopen control inside its hidden header. */
[data-testid="stExpandSidebarButton"] {
  visibility: visible;
  position: fixed;
  top: .25rem;
  left: .25rem;
  height: auto;
  z-index: 1000;
  color: var(--sn-text-secondary);
  background: var(--sn-bg);
  border-radius: var(--sn-radius-sm);
}
[data-testid="stAppViewContainer"] > .main { padding-top: var(--sn-space-4); }
[data-testid="stAppViewContainer"] > .main > div { max-width: 1800px; margin: 0 auto; padding: 0 var(--sn-space-4) var(--sn-space-6); }
[data-testid="stMainBlockContainer"] { max-width:1920px; padding:1.5rem 1.5rem 2rem; }
[data-testid="stSidebarUserContent"] { padding:1.4rem 1rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.5rem; }
[data-testid="stSidebar"] { width:220px !important; min-width:220px !important; background: #0b121b; border-right: var(--sn-border-width) solid var(--sn-border); min-width:250px; }
[data-testid="stSidebarContent"] { display:flex; flex-direction:column; min-height:100vh; }
[data-testid="stSidebar"] [data-testid="stRadio"] { display:none; }
[data-testid="stSidebar"] .stButton { margin:.12rem 0; }
[data-testid="stSidebar"] .stButton > button { background:transparent; border:0; border-radius:var(--sn-radius-sm); color:var(--sn-text-secondary); font-size:var(--sn-text-sm); justify-content:flex-start; padding:.45rem .6rem; text-align:left; }
[data-testid="stSidebar"] .stButton > button:hover { background:#15304b; color:var(--sn-text); border-color:transparent; }
[data-testid="stSidebar"] .stButton > button[kind="primary"] { background:#15304b; border-left:2px solid var(--sn-accent-cyan); color:var(--sn-text); }
.sn-sidebar-brand { display:flex; align-items:center; gap:.65rem; padding:.35rem 0 1.25rem; border-bottom:var(--sn-border-width) solid var(--sn-border); }
.sn-sidebar-brand-icon { color:var(--sn-accent-blue); font-size:1.8rem; line-height:1; }
.sn-sidebar-brand strong { color:var(--sn-text); font-size:1.1rem; letter-spacing:.12em; }
.sn-sidebar-brand small { display:block; margin-top:.18rem; }
.sn-sidebar-brand small, .sn-sidebar-section { color:var(--sn-text-muted); font-size:var(--sn-text-xs); letter-spacing:.14em; text-transform:uppercase; }
.sn-sidebar-section { margin:1.2rem 0 .4rem; }
.sn-sidebar-nav-item { color:var(--sn-text-secondary); border-radius:var(--sn-radius-sm); padding:.45rem .6rem; font-size:var(--sn-text-sm); margin:.12rem 0; }
.sn-sidebar-nav-item.active { color:var(--sn-text); background:#15304b; border-left:2px solid var(--sn-accent-cyan); }
.sn-sidebar-summary { margin-top:auto; background:var(--sn-surface-subtle); border:var(--sn-border-width) solid var(--sn-border); border-radius:var(--sn-radius-md); padding:.7rem; font-size:var(--sn-text-xs); color:var(--sn-text-secondary); }
.sn-sidebar-footer { color:var(--sn-text-muted); font-size:var(--sn-text-xs); padding:.8rem 0 0; }
[data-testid="stMetricLabel"] { color: var(--sn-text-muted); font-size: var(--sn-text-sm); }
[data-testid="stMetricValue"] { color: var(--sn-text); font-size: 1.2rem; }
h1 { letter-spacing: .16em; font-size: var(--sn-text-xl) !important; margin: 0; }
h2, h3 { letter-spacing: .03em; }
.sn-content { max-width: 1800px; margin: 0 auto; }
.sn-page-header > .sn-status { margin-left:auto; }
.sn-primary-grid { display:grid; grid-template-columns:1.25fr 1fr 1fr; gap:var(--sn-space-4); }
.sn-primary-panel { background:var(--sn-surface-raised); border:var(--sn-border-width) solid var(--sn-border-strong); border-radius:var(--sn-radius-lg); padding:var(--sn-space-5); min-height:11rem; box-shadow:var(--sn-shadow-panel); }
.sn-primary-panel h3 { color:var(--sn-text); font-size:var(--sn-text-lg); margin:0 0 var(--sn-space-3); }
.sn-primary-value { color:var(--sn-text); font-size:1.9rem; font-weight:800; line-height:1.1; }
.sn-primary-summary { color:var(--sn-accent-cyan); font-size:var(--sn-text-sm); letter-spacing:.04em; margin-top:var(--sn-space-2); }
.sn-primary-meta { color:var(--sn-text-secondary); font-size:var(--sn-text-sm); margin-top:var(--sn-space-3); line-height:1.6; }
.sn-session-ribbon { display:flex; flex-wrap:wrap; gap:var(--sn-space-2); padding:var(--sn-space-3) 0; }
.sn-session-ribbon .sn-data-badge { flex:1 1 8rem; justify-content:space-between; }
.sn-attention { border-left:3px solid var(--sn-warning); background:#211d0e; border-radius:var(--sn-radius-sm); padding:.55rem .8rem; color:var(--sn-text-secondary); font-size:var(--sn-text-sm); margin-bottom:var(--sn-space-3); }
.sn-attention strong { color:var(--sn-warning); display:block; margin-bottom:var(--sn-space-1); }
.sn-page-header { display:flex; align-items:center; gap:var(--sn-space-4); border-bottom:var(--sn-border-width) solid var(--sn-border); padding:0 0 var(--sn-space-3); margin-bottom:var(--sn-space-4); }
.sn-page-header-main { min-width: 190px; }
.sn-page-header-title { color:var(--sn-text); font-size:var(--sn-text-xl); letter-spacing:.08em; font-weight:750; }
.sn-page-header-subtitle, .sn-eyebrow, .eyebrow { color:var(--sn-text-muted); font-size:var(--sn-text-xs); letter-spacing:.14em; text-transform:uppercase; }
.sn-header-meta { display:grid; grid-template-columns:repeat(auto-fit,minmax(105px,1fr)); gap:var(--sn-space-4); flex:1; }
.sn-header-meta-item { color:var(--sn-text-muted); font-size:var(--sn-text-xs); letter-spacing:.08em; }
.sn-header-meta-item b { display:block; color:var(--sn-text); font-size:var(--sn-text-sm); letter-spacing:0; margin-top:var(--sn-space-1); overflow-wrap:anywhere; }
.sn-sidebar-item { color:var(--sn-text-secondary); font-size:var(--sn-text-sm); }
.sn-status { display:inline-flex; align-items:center; gap:var(--sn-space-2); border:var(--sn-border-width) solid var(--sn-border-strong); border-radius:999px; padding:.25rem .55rem; font-size:var(--sn-text-xs); font-weight:800; letter-spacing:.08em; }
.sn-status::before { content:""; width:.42rem; height:.42rem; border-radius:50%; background:currentColor; }
.sn-status-detail { color:var(--sn-text-muted); font-size:var(--sn-text-xs); margin-left:.3rem; letter-spacing:0; font-weight:500; }
.sn-status-online, .sn-status-ready, .sn-status-real, .tone-positive { color:#061b12; background:var(--sn-success); }
.sn-status-running, .sn-status-derived, .tone-info { color:#071625; background:var(--sn-accent-blue); }
.sn-status-starting, .sn-status-blocked, .sn-status-stale, .sn-status-degraded, .sn-status-insufficient_history, .tone-warning { color:#241b05; background:var(--sn-warning); }
.sn-status-offline, .sn-status-error, .tone-negative { color:#26070b; background:var(--sn-danger); }
.sn-status-unavailable { color:var(--sn-text); background:var(--sn-disabled); }
.sn-status-card-row { display:grid; grid-template-columns:repeat(7,1fr); gap:var(--sn-space-3); margin-bottom:var(--sn-space-4); }
.sn-status-card { display:flex; align-items:center; gap:var(--sn-space-3); background:var(--sn-surface-subtle); border:var(--sn-border-width) solid var(--sn-border); border-radius:var(--sn-radius-md); padding:.7rem .8rem; min-width:0; }
.sn-status-card > div:last-child { min-width:0; flex:1; }
.sn-status-card-icon { color:var(--sn-accent-cyan); font-size:var(--sn-icon-md); width:var(--sn-icon-md); text-align:center; }
.sn-status-card-label { color:var(--sn-text-muted); font-size:var(--sn-text-xs); text-transform:uppercase; letter-spacing:.08em; }
.sn-status-card-value { overflow-wrap:anywhere; color:var(--sn-text); font-size:var(--sn-text-lg); font-weight:750; margin-top:.15rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.sn-status-card-state { color:var(--sn-text-secondary); font-size:var(--sn-text-xs); margin-top:.12rem; }
.sn-status-card-positive .sn-status-card-state { color:var(--sn-success); }
.sn-status-card-warning .sn-status-card-state { color:var(--sn-warning); }
.sn-status-card-negative .sn-status-card-state { color:var(--sn-danger); }
.tone-neutral { color:var(--sn-text); background:#334354; }
.sn-panel, .panel { background:var(--sn-surface); border:var(--sn-border-width) solid var(--sn-border); border-radius:var(--sn-radius-md); padding:var(--sn-card-padding); box-shadow:var(--sn-shadow-panel); }
.sn-panel-title, .panel-title { color:var(--sn-text-muted); font-size:var(--sn-text-xs); letter-spacing:.12em; text-transform:uppercase; margin-bottom:.65rem; }
.sn-metric-card { background:var(--sn-surface); border:var(--sn-border-width) solid var(--sn-border); border-radius:var(--sn-radius-md); padding:var(--sn-card-padding); min-height:4.7rem; }
.sn-metric-label { color:var(--sn-text-muted); font-size:var(--sn-text-xs); text-transform:uppercase; letter-spacing:.08em; }
.sn-metric-value { color:var(--sn-text); font-size:1.65rem; font-weight:800; line-height:1.05; margin-top:var(--sn-space-2); overflow-wrap:anywhere; }
.sn-metric-positive .sn-metric-value { color:var(--sn-success); }
.sn-metric-negative .sn-metric-value { color:var(--sn-danger); }
.sn-metric-info .sn-metric-value { color:var(--sn-accent-blue); }
.sn-metric-warning .sn-metric-value { color:var(--sn-warning); }
.sn-metric-note, .last-note { color:var(--sn-warning); font-size:var(--sn-text-xs); margin-top:var(--sn-space-2); }
.big-value { font-size:1.65rem; font-weight:800; line-height:1.05; }
.sn-section-header, .section-label { color:var(--sn-text-muted); font-size:var(--sn-text-xs); letter-spacing:.14em; text-transform:uppercase; margin:var(--sn-section-gap) 0 .45rem; }
.sn-section-header small { color:var(--sn-text-secondary); letter-spacing:0; font-size:var(--sn-text-xs); margin-left:.5rem; text-transform:none; }
.sn-data-badge { display:inline-flex; align-items:center; border:var(--sn-border-width) solid var(--sn-border-strong); border-radius:var(--sn-radius-sm); color:var(--sn-text-secondary); padding:.18rem .4rem; font-size:var(--sn-text-xs); }
.sn-empty, .empty { color:var(--sn-text-muted); padding:.7rem 0; font-size:var(--sn-text-md); }
.sn-empty strong { color:var(--sn-text-secondary); display:block; margin-bottom:.2rem; }
.sn-health-tile { background:var(--sn-surface-subtle); border:var(--sn-border-width) solid var(--sn-border); border-radius:var(--sn-radius-md); padding:var(--sn-space-3); }
.sn-health-tile-label { color:var(--sn-text-muted); font-size:var(--sn-text-xs); text-transform:uppercase; }
.sn-health-tile-value { color:var(--sn-text); font-size:var(--sn-text-lg); font-weight:700; margin-top:var(--sn-space-1); }
.sn-progress-track { height:.35rem; background:var(--sn-border); border-radius:999px; overflow:hidden; margin-top:var(--sn-space-2); }
.sn-progress-fill { height:100%; background:var(--sn-accent-cyan); border-radius:inherit; }
.detail-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:.65rem .9rem; }
.detail-label { color:var(--sn-text-muted); font-size:var(--sn-text-xs); text-transform:uppercase; }
.detail-value { color:var(--sn-text); font-size:var(--sn-text-md); font-weight:650; margin-top:.12rem; overflow-wrap:anywhere; }
.ml-shell { display:flex; align-items:center; gap:1rem; background:var(--sn-surface-subtle); border:var(--sn-border-width) solid #23364d; border-radius:var(--sn-radius-lg); padding:.8rem 1rem; margin-bottom:.8rem; }
.ml-shell h1 { margin:.1rem 0 0; letter-spacing:.08em; }
.ml-eyebrow { color:#7890aa; font-size:var(--sn-text-xs); letter-spacing:.12em; text-transform:uppercase; }
.ml-status { border-radius:999px; padding:.25rem .55rem; font-size:var(--sn-text-xs); font-weight:800; }
.ml-status-online { color:#041b12; background:var(--sn-success); }
.ml-status-stale { color:#241b05; background:var(--sn-warning); }
.ml-status-offline { color:#26070b; background:var(--sn-danger); }
.ml-meta { display:grid; grid-template-columns:repeat(5,1fr); gap:1rem; flex:1; color:#7890aa; font-size:var(--sn-text-xs); letter-spacing:.08em; }
.ml-meta b { display:block; color:var(--sn-text); font-size:var(--sn-text-sm); letter-spacing:0; margin-top:.2rem; }
.ml-section-label { color:#7890aa; font-size:var(--sn-text-xs); letter-spacing:.14em; text-transform:uppercase; margin:.25rem 0 .35rem; }
.ml-context-card, .ml-panel { background:var(--sn-surface-subtle); border:var(--sn-border-width) solid #23364d; border-radius:var(--sn-radius-md); padding:1rem; }
.ml-context-card { padding:.7rem .65rem; min-height:78px; }
.ml-context-state { color:var(--sn-success); font-weight:750; margin-top:.3rem; font-size:.9rem; }
.ml-context-note { color:#9aacc0; font-size:var(--sn-text-xs); margin-top:.25rem; }
.ml-flow { display:flex; align-items:center; justify-content:space-between; gap:.45rem; color:#d8e5f2; font-size:var(--sn-text-xs); letter-spacing:.08em; }
.ml-flow b { color:var(--sn-success); font-size:1.1rem; }
.ml-graph-counts { display:flex; gap:1rem; color:#7890aa; font-size:var(--sn-text-xs); margin-top:1rem; }
.ml-empty { color:#7890aa; padding:.75rem 0; font-size:var(--sn-text-md); }
.ml-decision { display:flex; justify-content:space-between; align-items:center; border:var(--sn-border-width) solid #23364d; border-radius:var(--sn-radius-md); padding:.45rem .7rem; margin-top:0; }
.ml-decision span { color:#7890aa; font-size:var(--sn-text-xs); text-transform:uppercase; }
.ml-decision strong { font-size:1.35rem; letter-spacing:.08em; }
.ml-decision-long strong { color:var(--sn-success); }
.ml-decision-short strong { color:var(--sn-danger); }
.ml-decision-none strong { color:var(--sn-warning); }
.ml-decision-unavailable strong { color:#7890aa; }
.ml-mode-banner { display:flex; align-items:center; gap:.75rem; background:var(--sn-surface-raised); border:1px solid var(--sn-border-strong); border-radius:var(--sn-radius-md); padding:.55rem .75rem; margin-bottom:.7rem; }
.ml-mode-banner strong { color:var(--sn-accent-cyan); font-size:var(--sn-text-sm); letter-spacing:.12em; }
.ml-mode-banner span { color:var(--sn-text-secondary); font-size:var(--sn-text-sm); }
.ml-mode-banner small { color:var(--sn-text-muted); font-size:var(--sn-text-xs); margin-left:auto; }
.ml-change-grid { display:grid; grid-template-columns:repeat(6,1fr); gap:.6rem; background:var(--sn-surface-subtle); border:1px solid var(--sn-border); border-radius:var(--sn-radius-md); padding:.65rem .75rem; color:var(--sn-text-muted); font-size:var(--sn-text-xs); }
.ml-change-grid b { display:block; color:var(--sn-text); font-size:var(--sn-text-sm); margin-top:.2rem; overflow-wrap:anywhere; }
@media (max-width: 1300px) { .ml-meta { grid-template-columns:repeat(3,1fr); } }
@media (max-width: 1100px) { .detail-grid { grid-template-columns:repeat(2,1fr); } }
@media (max-width: 1280px) { .ml-change-grid { grid-template-columns:repeat(3,1fr); } }
@media (max-width: 1599px) { .sn-primary-grid { grid-template-columns:1fr 1fr; } }
@media (max-width: 1280px) { .sn-primary-grid { grid-template-columns:1fr; } .sn-header-meta { gap:var(--sn-space-2); } }
@media (max-width: 1599px) { .sn-status-card-row { grid-template-columns:repeat(4,1fr); } }
@media (max-width: 1280px) { .sn-status-card-row { grid-template-columns:repeat(3,1fr); } }
"""


def inject_design_system() -> None:
    """Install the shared tokens and structural styles once per Streamlit run."""
    st.markdown(f"<style>{DESIGN_SYSTEM_CSS}</style>", unsafe_allow_html=True)


def _state_value(state: UXState | str | None) -> str:
    return str(state.value if isinstance(state, UXState) else state or UXState.UNAVAILABLE.value)


def StatusChip(state: UXState | str | None, *, detail: str | None = None) -> None:
    value = _state_value(state)
    try:
        state_enum = UXState(value)
    except ValueError:
        state_enum = UXState.UNAVAILABLE
    description = detail or _STATE_DESCRIPTIONS[state_enum]
    st.markdown(
        f"<span class='sn-status sn-status-{value.lower()}'>{value}</span>"
        f"<span class='sn-status-detail'>{description}</span>",
        unsafe_allow_html=True,
    )


def SidebarItem(label: str, options: tuple[str, ...], *, default: int = 0) -> str:
    return st.radio(
        label, options, index=default, label_visibility="collapsed", key="primary_page"
    )


def StatusCard(icon: str, label: str, value: object, state: UXState | str | None = None) -> None:
    state_value = _state_value(state) if state is not None else "n/a"
    tone = (
        "positive"
        if state_value in {"ONLINE", "READY", "REAL"}
        else "negative"
        if state_value in {"OFFLINE", "ERROR", "BLOCKED"}
        else "warning"
    )
    st.markdown(
        f"<div class='sn-status-card sn-status-card-{tone}'><div class='sn-status-card-icon'>"
        f"{html.escape(icon)}</div><div><div class='sn-status-card-label'>"
        f"{html.escape(label)}</div><div class='sn-status-card-value'>{html.escape(str(value))}</div>"
        f"<div class='sn-status-card-state'>{html.escape(state_value)}</div></div></div>",
        unsafe_allow_html=True,
    )


def SessionRibbon(items: tuple[tuple[str, object], ...]) -> None:
    badges = "".join(
        f"<span class='sn-data-badge'><span>{html.escape(label)}</span>"
        f"<b>{html.escape(str(value if value is not None else 'n/a'))}</b></span>"
        for label, value in items
    )
    st.markdown(f"<div class='sn-session-ribbon'>{badges}</div>", unsafe_allow_html=True)


def PageHeader(
    title: str,
    *,
    eyebrow: str = "SN1PER / OPERATIONS COCKPIT",
    subtitle: str | None = None,
    state: UXState | str | None = None,
    metadata: Mapping[str, object] | None = None,
) -> None:
    items = "".join(
        f"<div class='sn-header-meta-item'>{html.escape(str(label).upper())}"
        f"<b>{html.escape(str(value))}</b></div>"
        for label, value in (metadata or {}).items()
    )
    status = _state_value(state) if state is not None else ""
    status_markup = (
        f"<span class='sn-status sn-status-{status.lower()}'>{status}</span>"
        if status else ""
    )
    subtitle_markup = (
        f"<div class='sn-page-header-subtitle'>{subtitle}</div>" if subtitle else ""
    )
    st.markdown(
        f"<div class='sn-page-header'><div class='sn-page-header-main'>"
        f"<div class='sn-page-header-subtitle'>{html.escape(eyebrow)}</div>"
        f"<div class='sn-page-header-title'>{html.escape(title)}</div>"
        f"{subtitle_markup}"
        f"</div>{status_markup}<div class='sn-header-meta'>{items}</div></div>",
        unsafe_allow_html=True,
    )


def SectionHeader(title: str, *, note: str | None = None) -> None:
    note_markup = f"<small>{note}</small>" if note else ""
    st.markdown(
        f"<div class='sn-section-header'>{title}{note_markup}</div>", unsafe_allow_html=True
    )


def MetricCard(
    label: str,
    value: object,
    *,
    note: str | None = None,
    tone: str = "neutral",
) -> None:
    note_markup = f"<div class='sn-metric-note'>{note}</div>" if note else ""
    st.markdown(
        f"<div class='sn-metric-card sn-metric-{tone}'><div class='sn-metric-label'>{label}</div>"
        f"<div class='sn-metric-value'>{value if value is not None else 'n/a'}</div>"
        f"{note_markup}</div>",
        unsafe_allow_html=True,
    )


@contextmanager
def SectionCard(title: str, *, note: str | None = None) -> Iterator[None]:
    note_markup = f"<div class='sn-metric-note'>{note}</div>" if note else ""
    st.markdown(
        f"<div class='sn-panel'><div class='sn-panel-title'>{title}</div>{note_markup}",
        unsafe_allow_html=True,
    )
    try:
        yield
    finally:
        st.markdown("</div>", unsafe_allow_html=True)


def DataBadge(label: str, value: object) -> None:
    st.markdown(
        f"<span class='sn-data-badge'>{label}: {value if value is not None else 'n/a'}</span>",
        unsafe_allow_html=True,
    )


def EmptyState(title: str = "No data available", *, detail: str | None = None) -> None:
    detail_markup = f"<span>{detail}</span>" if detail else ""
    st.markdown(
        f"<div class='sn-empty'><strong>{title}</strong>{detail_markup}</div>",
        unsafe_allow_html=True,
    )


def UnavailableState(detail: str = "This value is not available.") -> None:
    EmptyState("UNAVAILABLE", detail=detail)


def StaleState(age: object = None) -> None:
    detail = f"Last known value; age {age}." if age is not None else "Last known value."
    EmptyState("STALE", detail=detail)


def HealthTile(label: str, value: object, *, state: UXState | str | None = None) -> None:
    state_markup = f"<div class='sn-metric-note'>{_state_value(state)}</div>" if state else ""
    st.markdown(
        f"<div class='sn-health-tile'><div class='sn-health-tile-label'>{label}</div>"
        f"<div class='sn-health-tile-value'>{value if value is not None else 'n/a'}</div>"
        f"{state_markup}</div>",
        unsafe_allow_html=True,
    )


def ProgressMetric(label: str, value: float | None, *, maximum: float = 1.0) -> None:
    ratio = 0.0 if value is None else min(1.0, max(0.0, value / maximum))
    formatted = "n/a" if value is None else f"{value:.2f}"
    st.markdown(
        f"<div class='sn-health-tile'><div class='sn-health-tile-label'>{label}</div>"
        f"<div class='sn-health-tile-value'>{formatted}</div><div class='sn-progress-track'>"
        f"<div class='sn-progress-fill' style='width:{ratio * 100:.1f}%'></div></div></div>",
        unsafe_allow_html=True,
    )
