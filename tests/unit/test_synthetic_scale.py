import json
from datetime import datetime, timedelta, timezone

from typer.testing import CliRunner

from sn1per.cli import app
from sn1per.domain import MarketEvent
from sn1per.features.schema import FEATURE_NAMES
from sn1per.market.recorder import TickRecorder
from sn1per.market.scale import run_scale_study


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


def test_scale_study_is_incremental_and_deterministic(tmp_path) -> None:
    path = _real_path(tmp_path / "real")
    first = run_scale_study(path, scales=(2, 4), tick_count=80, seed=17)
    second = run_scale_study(path, scales=(2, 4), tick_count=80, seed=17)
    different = run_scale_study(path, scales=(2, 4), tick_count=80, seed=117)

    assert first["schema_version"] == "synthetic-scale-study-v1"
    assert first["study_kind"] == "UNIT_TEST_OR_REDUCED_STUDY"
    assert first["readiness_eligible"] is False
    assert first["synthetic_scale_ready"] is False
    assert first["deterministic_summary"] == second["deterministic_summary"]
    assert first["deterministic_summary"] != different["deterministic_summary"]
    assert [item["scale"] for item in first["scales"]] == [2, 4]
    assert first["scales"][-1]["coverage"]["total_ticks"] == 320
    assert first["resource"]["persistent_population_output"] is False
    assert first["resource"]["analysis_path"] == "FAST_DIVERSITY_WITH_FIDELITY_CHECKPOINTS"
    assert first["resource"]["fidelity_checkpoint_sessions"] <= 50
    assert first["calibration_provenance"]["real_symbol"] == "WING27"
    assert first["scales"][-1]["diversity"]["source_block_reuse"][
        "available_source_blocks"
    ] > 0
    final = first["scales"][-1]
    assert final["fast_diversity"]["sessions"] == 4
    assert final["fidelity_checkpoint"]["sessions"] == 4
    assert set(final["fidelity"]["feature_distribution"]) == set(FEATURE_NAMES)
    assert set(final["fidelity"]["time_to_outcome"]["LONG"]) == {
        "real", "synthetic", "mean_relative_delta", "std_relative_delta"
    }


def test_scale_study_cli_emits_json(tmp_path) -> None:
    path = _real_path(tmp_path / "real")
    result = CliRunner().invoke(
        app,
        ["synthetic-scale-study", str(path), "--scales", "2,4", "--ticks", "80"],
    )

    assert result.exit_code == 0, result.stdout
    report = json.loads(result.stdout)
    assert report["scales_evaluated"] == [2, 4]


def test_scale_study_derives_operational_length(tmp_path) -> None:
    path = _real_path(tmp_path / "real")
    report = run_scale_study(path, scales=(1,), seed=17)

    assert report["study_ticks_per_session"] >= 4096
    assert report["study_ticks_per_session"] % 2048 == 0
    assert report["scales"][0]["ticks_per_session"] == report["study_ticks_per_session"]


def test_scale_study_reports_runtime_bound_without_claiming_unmeasured_scales(tmp_path) -> None:
    path = _real_path(tmp_path / "real")
    report = run_scale_study(
        path, scales=(2,), tick_count=80, seed=17, max_runtime_seconds=0.001
    )

    assert report["requested_scales"] == (2,)
    assert report["scales_evaluated"] == ()
    assert report["stopped_early"] is True
    assert report["stop_reason"] == "max_runtime_seconds_exceeded"


def test_scale_study_worker_merge_matches_sequential_result(tmp_path) -> None:
    path = _real_path(tmp_path / "real")
    sequential = run_scale_study(path, scales=(2, 4), tick_count=80, seed=17)
    parallel = run_scale_study(path, scales=(2, 4), tick_count=80, seed=17, workers=2)

    assert parallel["deterministic_summary"] == sequential["deterministic_summary"]
