from datetime import datetime, timedelta, timezone

from sn1per.domain import MarketEvent
from sn1per.features.schema import FEATURE_NAMES
from sn1per.market.recorder import TickRecorder
from sn1per.market.session_length import _event_metrics, run_session_length_study


def _real_path(tmp_path):
    start = datetime(2026, 8, 31, 12, tzinfo=timezone.utc)
    events = [
        MarketEvent(
            timestamp_utc=start + timedelta(milliseconds=100 * index),
            bid=100 + index,
            ask=101 + index,
            last=100.5 + index,
            volume=10 + index % 4,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(240)
    ]
    return TickRecorder(tmp_path).record(events, symbol="WING27", session_id="real").path


def test_session_length_study_is_deterministic_and_uses_production_paths(tmp_path) -> None:
    path = _real_path(tmp_path / "real")
    first = run_session_length_study(
        path, lengths=(64, 128), population=2, seed=17, warmup_ticks=10, tail_guard_ticks=16
    )
    second = run_session_length_study(
        path, lengths=(64, 128), population=2, seed=17, warmup_ticks=10, tail_guard_ticks=16
    )

    assert first["schema_version"] == "synthetic-session-length-study-v1"
    assert first["deterministic_summary"] == second["deterministic_summary"]
    assert first["training_window_policy"]["name"] == "LONG_SESSIONS_WITH_CAUSAL_WINDOWS"
    assert first["operational_fidelity_ready"] is False
    assert first["generator_changed"] is True
    assert first["model_trained_or_promoted"] is False
    for item in first["lengths"]:
        assert set(item["regions"]) == {"full", "post_warmup", "steady_state"}
        assert set(item["regions"]["full"]["fidelity"]["feature_distribution"]) == set(
            FEATURE_NAMES
        )
        assert item["similarity"]["path_signature_count"] == 2
        metrics = item["regions"]["steady_state"]["fidelity"]["metrics"]
        assert "cumulative_displacement_h1000_ticks" in metrics
        assert "realized_volatility_p50" in metrics
        assert item["regions"]["steady_state"]["fidelity"][
            "feature_divergence_summary"
        ]["worst_feature"] in FEATURE_NAMES
        assert item["diversity"]["regime_sequence_unique_count"] >= 1
        assert 0 <= item["diversity"]["exact_duplicate_rate_mean"] < 1


def test_event_metrics_excludes_crossed_quotes_from_spread() -> None:
    start = datetime(2026, 8, 31, 12, tzinfo=timezone.utc)
    events = (
        MarketEvent(start, 100, 101, 100, 1),
        MarketEvent(start + timedelta(milliseconds=10), 100, 99, 100, 1),
        MarketEvent(start + timedelta(milliseconds=20), 100, 102, 101, 1),
    )

    metrics = _event_metrics(events, tick_size=1)

    assert metrics["spread_mean"] == 1.5
