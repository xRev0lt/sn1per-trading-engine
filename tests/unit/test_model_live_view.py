import json
from datetime import datetime, timezone
from pathlib import Path

from streamlit.testing.v1 import AppTest

from sn1per.cockpit.model_live_view import _activation_graph_payload, _graph_document
from sn1per.domain import (
    Decision,
    DecisionSide,
    ExplanationChannel,
    ExplanationContribution,
    ExplanationFeatureGroup,
    ExplanationSnapshot,
    FeatureSnapshot,
    Prediction,
)
from sn1per.telemetry import ModelLiveReadModel, read_model_live

APP = Path(__file__).parents[2] / "src" / "sn1per" / "cockpit" / "app.py"


def _config(path: Path, data_dir: Path) -> Path:
    path.write_text(f"storage:\n  data_dir: {data_dir.as_posix()}\n", encoding="utf-8")
    return path


def _publish(path: Path) -> ModelLiveReadModel:
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    feature_snapshot = FeatureSnapshot(
        timestamp, "features-v0", {"return_1": 0.1, "momentum_5": -0.2}
    )
    prediction = Prediction(timestamp, 0.7, 0.3, "model-live-test", "features-v0")
    long_channel = ExplanationChannel(
        base_contribution=0.01,
        contributions=(
            ExplanationContribution("return_1", 0.4, 0.4, ExplanationFeatureGroup.MOMENTUM),
            ExplanationContribution("momentum_5", -0.1, 0.1, ExplanationFeatureGroup.MOMENTUM),
        ),
        raw_margin=0.8,
        reconstructed_raw_margin=0.8,
        probability=0.7,
    )
    short_channel = ExplanationChannel(
        base_contribution=-0.02,
        contributions=(
            ExplanationContribution("return_1", -0.2, 0.2, ExplanationFeatureGroup.MOMENTUM),
            ExplanationContribution("momentum_5", 0.3, 0.3, ExplanationFeatureGroup.MOMENTUM),
        ),
        raw_margin=-0.5,
        reconstructed_raw_margin=-0.5,
        probability=0.3,
    )
    explanation = ExplanationSnapshot.from_prediction(
        feature_snapshot,
        prediction,
        Decision(timestamp, DecisionSide.LONG, 0.7),
        long_explanation=long_channel,
        short_explanation=short_channel,
    )
    publisher = ModelLiveReadModel(path)
    publisher.update(explanation)
    publisher.flush()
    return publisher


def test_model_live_navigation_and_online_shell(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    publisher = _publish(data_dir / "model_live.json")
    try:
        at = AppTest.from_file(str(APP)).run(timeout=30)
        at.text_input[0].set_value(str(_config(tmp_path / "config.yaml", data_dir))).run(timeout=30)
        at.radio[0].set_value("Model Live").run(timeout=30)

        assert not at.exception
        assert [metric.label for metric in at.metric] == [
            "P_LONG",
            "P_SHORT",
            "EDGE",
            "Overall state",
        ]
        assert [metric.value for metric in at.metric] == [
            "0.7000",
            "0.3000",
            "0.4000",
            "INSUFFICIENT_DATA",
        ]
        assert any("Model Live" in item.value for item in at.markdown)
        assert any("Model brain / activation graph" in item.value for item in at.markdown)
        assert any(button.label == "▸ Model Live View" for button in at.button)
    finally:
        publisher.close()


def test_model_live_offline_shell_is_explicit(tmp_path: Path) -> None:
    config = _config(tmp_path / "config.yaml", tmp_path / "missing-data")
    at = AppTest.from_file(str(APP)).run(timeout=30)
    at.text_input[0].set_value(str(config)).run(timeout=30)
    at.radio[0].set_value("Model Live").run(timeout=30)

    assert not at.exception
    assert any("OFFLINE" in item.value for item in at.warning)
    assert [metric.label for metric in at.metric] == ["Overall state"]


def test_model_live_historical_selection_exposes_inspecting_mode(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    publisher = _publish(data_dir / "model_live.json")
    try:
        at = AppTest.from_file(str(APP)).run(timeout=30)
        at.text_input[0].set_value(str(_config(tmp_path / "config.yaml", data_dir))).run(timeout=30)
        at.radio[0].set_value("Model Live").run(timeout=30)
        assert not at.exception
        prediction_selector = next(
            item for item in at.selectbox if item.label == "Prediction inspection"
        )
        historical_label = prediction_selector.options[1]
        prediction_id = historical_label.rsplit(" · ", 1)[-1]
        prediction_selector.set_value(f"0:{prediction_id}").run(timeout=30)

        assert not at.exception
        rendered = "\n".join(item.value for item in at.markdown)
        assert "INSPECTING" in rendered
        assert any(button.label == "Return to Live" for button in at.button)
        next(button for button in at.button if button.label == "Return to Live").click().run(
            timeout=30
        )
        assert not at.exception
        assert "LIVE" in "\n".join(item.value for item in at.markdown)
    finally:
        publisher.close()


def test_model_live_controls_filter_window_and_graph_selection(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    publisher = _publish(data_dir / "model_live.json")
    try:
        at = AppTest.from_file(str(APP)).run(timeout=30)
        at.text_input[0].set_value(str(_config(tmp_path / "config.yaml", data_dir))).run(timeout=30)
        at.radio[0].set_value("Model Live").run(timeout=30)

        assert not at.exception
        assert {item.label for item in at.selectbox} >= {
            "Prediction filter",
            "History window",
            "Prediction inspection",
            "Inspect graph node",
        }
        graph_selector = next(item for item in at.selectbox if item.label == "Inspect graph node")
        assert graph_selector.options[0] == "Clear selection"
        graph_selector.set_value("input:return_1").run(timeout=30)
        assert not at.exception
        selected_graph = next(item for item in at.selectbox if item.label == "Inspect graph node")
        assert selected_graph.value == "input:return_1"

        prediction_filter = next(item for item in at.selectbox if item.label == "Prediction filter")
        prediction_filter.set_value("SHORT").run(timeout=30)
        assert not at.exception
        history_window = next(item for item in at.selectbox if item.label == "History window")
        history_window.set_value("5 min").run(timeout=30)
        assert not at.exception
    finally:
        publisher.close()


def test_cockpit_shell_keeps_all_six_screens_in_shared_shell() -> None:
    at = AppTest.from_file(str(APP)).run(timeout=30)
    at.radio[0].set_value("Cockpit").run(timeout=30)
    assert not at.exception
    assert not at.tabs
    assert set(at.radio[0].options) == {
        "Cockpit",
        "Market",
        "Operations",
        "Model Live",
        "Learning",
        "Experience",
        "System",
    }
    rendered = "\n".join(item.value for item in at.markdown)
    assert "Primary intelligence" in rendered
    assert "Market intelligence" in rendered
    assert "Model intelligence" in rendered
    assert "Position / execution" in rendered
    assert "Session context" in rendered
    assert "Sn1per Operations Cockpit" in rendered
    for label in (
        "Runtime",
        "Symbol",
        "Active model",
        "Maturity",
        "Heartbeat",
        "Learning",
        "Market",
    ):
        assert label in rendered
    assert {button.label for button in at.button} >= {"▸ Cockpit", "▸ Mercado", "▸ Operações"}
    for route in ("Learning", "Experience", "System"):
        at.radio[0].set_value(route).run(timeout=30)
        assert not at.exception
        assert not at.tabs
        assert route in "\n".join(item.value for item in at.markdown)


def test_operations_screen_has_position_decision_timeline_and_health() -> None:
    at = AppTest.from_file(str(APP)).run(timeout=30)
    at.radio[0].set_value("Operations").run(timeout=30)

    assert not at.exception
    rendered = "\n".join(item.value for item in at.markdown)
    for section in (
        "Operações",
        "Position / execution",
        "Decision / eligibility",
        "Session performance",
        "Operational timeline",
        "Risk & health",
        "Reconciliation",
    ):
        assert section in rendered


def test_market_screen_has_structured_unavailable_state() -> None:
    at = AppTest.from_file(str(APP)).run(timeout=30)
    at.radio[0].set_value("Market").run(timeout=30)

    assert not at.exception
    rendered = "\n".join(item.value for item in at.markdown)
    assert "Mercado" in rendered
    assert "Market canvas" in rendered
    assert "Market state" in rendered
    assert "Primary intelligence" in rendered
    assert "INSUFFICIENT_HISTORY" in rendered or "UNAVAILABLE" in rendered


def test_market_screen_renders_available_market_state(tmp_path: Path) -> None:
    data_dir = tmp_path / "data" / "experience"
    data_dir.mkdir(parents=True)
    events = [
        {
            "timestamp_utc": f"2026-01-01T00:00:0{index}Z",
            "symbol": "WINV26",
            "bid": 100.0 + index,
            "ask": 100.2 + index,
            "last": 100.1 + index,
            "volume": 10 + index,
        }
        for index in range(3)
    ]
    (data_dir / "market_events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events), encoding="utf-8"
    )
    config = _config(tmp_path / "config.yaml", tmp_path / "data")
    at = AppTest.from_file(str(APP)).run(timeout=30)
    at.text_input[0].set_value(str(config)).run(timeout=30)
    at.radio[0].set_value("Market").run(timeout=30)

    assert not at.exception
    rendered = "\n".join(item.value for item in at.markdown)
    assert "Market canvas" in rendered
    assert "AGREE" in rendered or "DIVERGE" in rendered or "OBSERVING" in rendered


def test_activation_graph_is_bounded_traceable_and_interactive(tmp_path: Path) -> None:
    publisher = _publish(tmp_path / "model_live.json")
    try:
        telemetry = read_model_live(tmp_path / "model_live.json")
        payload = _activation_graph_payload(telemetry, top_n=1)
        assert payload["available"] is True
        assert [node["kind"] for node in payload["nodes"]].count("feature") == 1
        edges = payload["edges"]
        assert {edge["side"] for edge in edges} == {"LONG", "SHORT"}
        assert all(edge["value"] is not None for edge in edges)
        document = _graph_document(payload)
        assert "mouseenter" in document
        assert "animation:flow" in document
        assert "MODEL BRAIN" in document
        assert "SEMANTIC GROUPS" in document
        assert "SIDE PRESSURE" in document
        assert "window.updateBrain" in document
    finally:
        publisher.close()


def test_brain_preserves_signed_evidence_and_all_semantic_groups(tmp_path: Path) -> None:
    from sn1per.cockpit.model_brain import GROUPS

    publisher = _publish(tmp_path / "model_live.json")
    try:
        telemetry = read_model_live(tmp_path / "model_live.json")
        before = telemetry.current_snapshot.to_dict()
        payload = _activation_graph_payload(telemetry)
        assert payload == _activation_graph_payload(telemetry)
        nodes = {node["id"]: node for node in payload["nodes"]}
        assert {n["label"] for n in nodes.values() if n["kind"] == "group"} == set(GROUPS)
        assert nodes["group:Trend"]["long"] is None
        assert nodes["input:return_1"]["long"] == 0.4
        assert nodes["input:return_1"]["short"] == -0.2
        for side, groups in (
            ("LONG", telemetry.current_snapshot.grouped_long_contributions),
            ("SHORT", telemetry.current_snapshot.grouped_short_contributions),
        ):
            assert nodes[f"output:{side}"]["value"] == sum(
                group.signed_contribution for group in groups
            )
        assert all(e["source"] in nodes and e["target"] in nodes for e in payload["edges"])
        assert telemetry.current_snapshot.to_dict() == before
    finally:
        publisher.close()


def test_pending_explanation_retains_identified_graph_without_regressing_current_cycle(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    from sn1per.cockpit import model_live_view as view

    path = tmp_path / "model_live.json"
    publisher = _publish(path)
    try:
        complete = read_model_live(path)
        monkeypatch.setattr(view.st, "session_state", {})
        pending = replace(
            complete,
            current_snapshot=replace(
                complete.current_snapshot, prediction_id="new-pending", p_long=0.2,
                long_explanation=None, short_explanation=None, features=(),
                market_context={"explanation_state": "PENDING"},
            ),
            current_cycle=None,
        )
        # Also recovers on first cockpit startup during a pending cycle.
        shown = view._completed_explanation_view(pending, path, "LIVE")
        assert shown.current_snapshot.prediction_id == complete.current_snapshot.prediction_id
        assert shown.current_snapshot.long_explanation == complete.current_snapshot.long_explanation
        assert shown.current_is_historical
        assert pending.current_snapshot.prediction_id == "new-pending"
        assert pending.current_snapshot.p_long == 0.2
        assert view._completed_explanation_view(pending, path, "INSPECTING") is pending
        assert view._completed_explanation_view(complete, path, "LIVE") is complete
    finally:
        publisher.close()


def test_operations_missing_position_is_not_reported_as_flat(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        f"storage:\n  data_dir: {(tmp_path / 'empty').as_posix()}\n"
        f"  status_file: {(tmp_path / 'missing-status.json').as_posix()}\n"
    )
    at = AppTest.from_file(str(APP)).run(timeout=30)
    at.text_input[0].set_value(str(config)).run(timeout=30)
    at.radio[0].set_value("Operations").run(timeout=30)
    assert not at.exception
    rendered = "\n".join(item.value for item in at.markdown)
    assert "Position / execution" in rendered
    assert "FLAT" not in rendered
    assert "UNAVAILABLE" in rendered


def test_inspection_remains_on_prediction_after_history_eviction(tmp_path: Path) -> None:
    from dataclasses import replace
    from datetime import timedelta

    data_dir = tmp_path / "data"
    publisher = _publish(data_dir / "model_live.json")
    try:
        first = read_model_live(data_dir / "model_live.json").current_snapshot
        at = AppTest.from_file(str(APP)).run(timeout=30)
        at.text_input[0].set_value(str(_config(tmp_path / "config.yaml", data_dir))).run(timeout=30)
        at.radio[0].set_value("Model Live").run(timeout=30)
        selector = next(item for item in at.selectbox if item.label == "Prediction inspection")
        selector.set_value("0:cycle-000000000001").run(timeout=30)
        for index in range(60):
            publisher.update(
                replace(
                    first,
                    prediction_id=f"new-{index}",
                    timestamp_utc=first.timestamp_utc + timedelta(seconds=index + 1),
                )
            )
        publisher.flush()
        at.run(timeout=30)
        assert not at.exception
        assert at.session_state["_model_live_displayed"].current_snapshot == first
        assert "INSPECTING" in "\n".join(item.value for item in at.markdown)
        assert len(at.session_state["model_live_graph_payload"]) == 1
    finally:
        publisher.close()


def test_optional_health_failure_does_not_hide_other_panels(tmp_path, monkeypatch) -> None:
    import sn1per.cockpit.model_live_view as view

    visited = []
    def failed_health(*args):
        raise ValueError("corrupt optional state")

    monkeypatch.setattr(view, "_render_detail_and_health", failed_health)
    monkeypatch.setattr(view, "_render_historical_pattern_memory",
                        lambda *args: visited.append("memory"))
    monkeypatch.setattr(view, "_render_active_candidate_comparison",
                        lambda *args: visited.append("comparison"))
    at = AppTest.from_file(str(APP)).run(timeout=30)
    config = _config(tmp_path / "config.yaml", tmp_path / "data")
    at.text_input[0].set_value(str(config)).run(timeout=30)
    at.radio[0].set_value("Model Live").run(timeout=30)
    assert not at.exception
    assert visited == ["memory", "comparison"]
    assert any("Model Health: UNAVAILABLE" in item.value for item in at.warning)
