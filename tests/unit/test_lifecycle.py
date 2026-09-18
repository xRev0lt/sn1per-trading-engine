from sn1per.ml.lifecycle import compare_reports, real_retraining_due


def _report(expectancy: float, brier: float = 0.30, drawdown: float = 5) -> dict:
    evaluation = {
        side: {"test": {"brier_score": brier, "calibration": {"absolute_rate_gap": 0.02}}}
        for side in ("LONG", "SHORT")
    }
    return {
        "evaluation": evaluation,
        "replay": {
            "metrics": {
                "expectancy_per_trade": expectancy,
                "win_rate": 0.6,
                "profit_factor": 1.5,
                "max_drawdown_points": drawdown,
                "opportunities_evaluated": 100,
                "decisions": {"LONG": 10, "SHORT": 10, "NONE": 80},
            }
        },
    }


def test_materially_better_candidate_is_promoted() -> None:
    result = compare_reports(_report(1), _report(10))
    assert result.action == "PROMOTE"
    assert result.net_improvement >= 0.02


def test_worse_and_severely_regressed_candidates_are_archived() -> None:
    assert compare_reports(_report(10), _report(-10)).action == "ARCHIVE"
    severe = compare_reports(
        _report(10, brier=0.1, drawdown=1), _report(-40, brier=0.5, drawdown=100)
    )
    assert severe.action == "ARCHIVE"
    assert severe.reason == "severe_regression"


def test_one_metric_regression_can_be_outweighed_by_net_evidence() -> None:
    result = compare_reports(_report(1, brier=0.30), _report(10, brier=0.45))
    assert result.action == "PROMOTE"


def test_only_real_finalized_examples_satisfy_trigger() -> None:
    assert real_retraining_due(10, 10)
    assert not real_retraining_due(9, 10)


def test_registry_summary_is_incremental_across_fresh_handles(tmp_path, monkeypatch) -> None:
    from sn1per.ml.registry import ModelRegistry, _lifecycle_projection

    registry = ModelRegistry(tmp_path)
    registry._record_event({"event": "REGISTERED", "model_id": "first"})
    assert registry.lifecycle_summary()["latest_candidate_id"] == "first"
    projection = _lifecycle_projection(str(registry.telemetry_path.resolve()))
    first_offset = projection.offset
    for _ in range(100):
        assert ModelRegistry(tmp_path).lifecycle_summary()["latest_candidate_id"] == "first"
    assert projection.offset == first_offset
    registry._record_event({"event": "ARCHIVED", "model_id": "first"})
    assert registry.lifecycle_summary()["candidate_archive_rejection_count"] == 1
    assert projection.offset > first_offset
    assert len(projection.values) <= 5


def test_registry_summary_recovers_replaced_optional_history(tmp_path) -> None:
    import json

    from sn1per.ml.registry import ModelRegistry

    registry = ModelRegistry(tmp_path)
    registry._record_event({"event": "ARCHIVED", "model_id": "old"})
    assert registry.lifecycle_summary()["candidate_archive_rejection_count"] == 1
    registry.telemetry_path.write_text(json.dumps({
        "event": "REGISTERED", "model_id": "replacement-with-longer-provenance",
        "reason": "external index rebuild with different history contents",
    }) + "\n", encoding="utf-8")
    summary = registry.lifecycle_summary()
    assert summary["candidate_archive_rejection_count"] == 0
    assert summary["latest_candidate_id"] == "replacement-with-longer-provenance"
