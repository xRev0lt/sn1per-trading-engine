from sn1per.cockpit.design_system import DESIGN_SYSTEM_CSS, UXState


def test_design_system_exposes_required_tokens_and_states() -> None:
    for token in (
        "--sn-bg",
        "--sn-surface",
        "--sn-border",
        "--sn-text",
        "--sn-accent-blue",
        "--sn-accent-cyan",
        "--sn-success",
        "--sn-danger",
        "--sn-warning",
        "--sn-intelligence",
        "--sn-disabled",
        "--sn-space-4",
        "--sn-radius-md",
        "--sn-card-padding",
    ):
        assert token in DESIGN_SYSTEM_CSS
    assert {state.value for state in UXState} >= {
        "ONLINE",
        "OFFLINE",
        "READY",
        "RUNNING",
        "BLOCKED",
        "REAL",
        "DERIVED",
        "STALE",
        "DEGRADED",
        "UNAVAILABLE",
        "INSUFFICIENT_HISTORY",
        "ERROR",
    }


def test_design_system_exposes_reusable_primitives() -> None:
    source = DESIGN_SYSTEM_CSS
    for class_name in (
        "sn-page-header",
        "sn-status",
        "sn-metric-card",
        "sn-panel",
        "sn-data-badge",
        "sn-empty",
        "sn-health-tile",
        "sn-progress-track",
        "sn-section-header",
    ):
        assert f".{class_name}" in source
