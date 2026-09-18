from dataclasses import replace
from datetime import datetime
from pathlib import Path

from sn1per.config import load_config
from sn1per.domain import Decision, DecisionSide, Prediction
from sn1per.labels.offline import RecordedLabelResult
from sn1per.learning import loop
from sn1per.ml import (
    ModelRegistry,
    PromotionEvaluation,
    build_datasets,
    split_temporal,
    train_baseline,
)
from sn1per.replay import DecisionRecord, ReplayTradingResult
from tests.unit.test_ml import _records


def _labeled(session_id: str) -> RecordedLabelResult:
    snapshots, labels = _records()
    return RecordedLabelResult(
        path=Path(session_id + ".parquet"),
        labels=replace(
            _label_result(labels),
            labels=tuple(replace(label, session_id=session_id) for label in labels),
        ),
        feature_snapshot_count=len(snapshots),
        events=(),
        snapshots=tuple(snapshots),
    )


def _label_result(labels):
    from sn1per.labels.labeler import LabelingResult

    return LabelingResult(
        labels=tuple(labels),
        candidate_timestamp_count=len(labels),
        eligible_timestamp_count=len(labels),
        skipped_timestamp_count=0,
    )


def _replay_result(path: Path, model_id: str, discovered: bool) -> ReplayTradingResult:
    if discovered:
        timestamp = _records(1)[0][0].timestamp_utc
        prediction = Prediction(timestamp, 0.8, 0.2, model_id, "features-v0")
        decision = Decision(timestamp, DecisionSide.LONG, 0.8, ("long_threshold",))
        decisions = (DecisionRecord(prediction, decision, False),)
    else:
        decisions = ()
    return ReplayTradingResult(
        path=path,
        speed="MAX",
        decisions=decisions,
        trades=(),
        metrics={"prediction_skipped_count": 0},
    )


def test_maturation_combines_unique_sessions_and_compares_discovery(tmp_path, monkeypatch) -> None:
    snapshots, labels = _records()
    datasets = build_datasets(snapshots, labels)
    baseline_models = [
        train_baseline(dataset, split_temporal(dataset))
        for dataset in (datasets.long, datasets.short)
    ]
    baseline_path = ModelRegistry(tmp_path / "baseline").register(
        baseline_models, [datasets.long, datasets.short], model_id="baseline-001"
    )
    baseline_metadata_before = (baseline_path / "metadata.json").read_bytes()
    prepared = {"session-a": _labeled("session-a"), "session-b": _labeled("session-b")}
    monkeypatch.setattr(
        loop,
        "process_recorded_session_labels",
        lambda path, **_: prepared[Path(path).stem],
    )
    captured_schema_versions = []
    original_build_datasets = loop.build_datasets

    def capture_build_datasets(*args, **kwargs):
        captured_schema_versions.append(kwargs.get("feature_schema_version"))
        return original_build_datasets(*args, **kwargs)

    monkeypatch.setattr(loop, "build_datasets", capture_build_datasets)

    def fake_replay(path, predictor, strategy, execution, **_):
        return _replay_result(
            Path(path),
            predictor.model_id,
            (predictor.model_id.startswith("candidate") and Path(path).stem == "session-b")
            or (predictor.model_id.startswith("baseline") and Path(path).stem == "session-a"),
        )

    monkeypatch.setattr(loop, "replay_trading", fake_replay)
    result = loop.mature(
        ["session-a.parquet", "session-a.parquet", "session-b.parquet"],
        baseline_model=baseline_path,
        model_root=tmp_path / "candidate",
        report_root=tmp_path / "reports",
        candidate_id="candidate-001",
        config=load_config("sn1per.yaml"),
    )

    report = result.report
    assert report["unique_sessions"] == 2
    assert report["training_examples"] == {"LONG": 72, "SHORT": 72, "total": 144}
    assert report["baseline_model_id"] == "baseline-001"
    assert report["candidate_model_id"] == "candidate-001"
    assert report["replay"]["baseline"]["sessions"] == 2
    assert report["replay"]["candidate"]["sessions"] == 2
    assert report["opportunity_discovery"]["candidate_only_count"] == 1
    assert report["opportunity_discovery"]["baseline_only_count"] == 1
    assert report["promotion"]["promoted"] is False
    assert datetime.fromisoformat(report["promotion"]["completed_at_utc"]).tzinfo is not None
    assert report["experience_schema_version"] == "experience-v1"
    assert report["feature_schema_version"] == "features-v0"
    assert captured_schema_versions[:2] == ["features-v0", "features-v0"]
    assert {
        "opportunities_evaluated",
        "trades",
        "wins",
        "losses",
        "win_rate",
        "expectancy_per_trade",
        "profit_factor",
        "max_drawdown_points",
    }.issubset(report["replay"]["candidate"]["metrics"])
    assert {"roc_auc", "pr_auc", "brier_score", "calibration"}.issubset(
        report["evaluation"]["candidate"]["LONG"]["test"]
    )
    assert result.report_path.exists()
    assert (baseline_path / "metadata.json").exists()
    assert (baseline_path / "long.ubj").exists()
    assert (baseline_path / "metadata.json").read_bytes() == baseline_metadata_before
    assert (tmp_path / "candidate" / "lifecycle.jsonl").read_text(encoding="utf-8").count(
        '"event": "ARCHIVED"'
    ) == 1

    repeated = loop.mature(
        ["session-a.parquet", "session-a.parquet", "session-b.parquet"],
        baseline_model=baseline_path,
        model_root=tmp_path / "candidate-repeat",
        report_root=tmp_path / "reports-repeat",
        candidate_id="candidate-001",
        config=load_config("sn1per.yaml"),
    )
    assert repeated.report == report | {
        "promotion": report["promotion"] | {
            "completed_at_utc": repeated.report["promotion"]["completed_at_utc"]
        }
    }


def test_maturation_automatically_promotes_better_candidate(tmp_path, monkeypatch) -> None:
    snapshots, labels = _records()
    datasets = build_datasets(snapshots, labels)
    baseline_models = [
        train_baseline(dataset, split_temporal(dataset))
        for dataset in (datasets.long, datasets.short)
    ]
    baseline_path = ModelRegistry(tmp_path / "baseline").register(
        baseline_models, [datasets.long, datasets.short], model_id="baseline-promote"
    )
    monkeypatch.setattr(
        loop,
        "process_recorded_session_labels",
        lambda path, **_: _labeled(Path(path).stem),
    )
    monkeypatch.setattr(
        loop,
        "replay_trading",
        lambda path, *args, **kwargs: _replay_result(Path(path), "x", True),
    )
    monkeypatch.setattr(
        loop,
        "compare_reports",
        lambda *args, **kwargs: PromotionEvaluation(0.0, 0.5, 0.5, "PROMOTE", "better"),
    )
    result = loop.mature(
        ["session-promote.parquet"],
        baseline_model=baseline_path,
        model_root=tmp_path / "candidate",
        report_root=tmp_path / "reports",
        candidate_id="candidate-promote",
        config=load_config("sn1per.yaml"),
    )
    assert result.report["promotion"]["promoted"] is True
    assert ModelRegistry(tmp_path / "candidate").active().name == "sn1per_candidate-promote"
