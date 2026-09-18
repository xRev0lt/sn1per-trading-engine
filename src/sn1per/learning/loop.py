"""Bounded offline dataset → train → replay → comparison workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

import numpy as np

from ..config import Config
from ..domain import DecisionSide
from ..execution import SimulatedExecution
from ..experience import EXPERIENCE_SCHEMA_VERSION
from ..features.schema import FEATURE_SCHEMA_VERSION
from ..labels import LabelingError, process_recorded_session_labels
from ..labels.contracts import LabelOutcome, LabelSide
from ..ml import (
    DATASET_SCHEMA_VERSION,
    BinaryDataset,
    DatasetBuildResult,
    DatasetError,
    ModelRegistry,
    build_datasets,
    load_model_bundle,
    split_temporal,
    train_baseline,
)
from ..ml.lifecycle import PromotionEvaluation, compare_reports
from ..replay import ReplayTradingResult, replay_trading
from ..strategy import OpportunityLifecycle, Strategy


class LearningError(ValueError):
    """Raised when an offline maturation cycle cannot be completed safely."""


@dataclass(frozen=True, slots=True)
class MaturationResult:
    candidate_path: Path
    report_path: Path
    report: dict[str, Any]


def _merge_dataset_results(results: Iterable[DatasetBuildResult]) -> DatasetBuildResult:
    result_list = tuple(results)
    if not result_list:
        raise LearningError("at least one recorded session is required")
    datasets: dict[LabelSide, BinaryDataset] = {}
    excluded = {outcome: 0 for outcome in LabelOutcome}
    missing_features = 0
    missing_snapshots = 0
    for result in result_list:
        for outcome, count in result.excluded_outcome_counts.items():
            excluded[outcome] += count
        missing_features += result.skipped_missing_feature_count
        missing_snapshots += result.skipped_missing_snapshot_count
    for side in (LabelSide.LONG, LabelSide.SHORT):
        parts = [result.datasets[side] for result in result_list]
        feature_names = parts[0].feature_names
        feature_schema_version = parts[0].feature_schema_version
        if any(part.feature_names != feature_names for part in parts[1:]):
            raise LearningError("sessions use incompatible feature schemas")
        if any(part.feature_schema_version != feature_schema_version for part in parts[1:]):
            raise LearningError("sessions use incompatible feature schema versions")
        rows = []
        for part in parts:
            rows.extend(
                zip(
                    part.timestamps_utc,
                    part.session_ids,
                    part.source_sequences,
                    part.features,
                    part.targets,
                    part.origins,
                    strict=True,
                )
            )
        rows.sort(key=lambda row: (row[0], row[1], row[2] is None, row[2] or -1))
        datasets[side] = BinaryDataset(
            side=side,
            feature_names=feature_names,
            features=np.asarray([row[3] for row in rows], dtype=np.float64).reshape(
                (-1, len(feature_names))
            ),
            targets=np.asarray([row[4] for row in rows], dtype=np.int64),
            timestamps_utc=tuple(row[0] for row in rows),
            session_ids=tuple(row[1] for row in rows),
            source_sequences=tuple(row[2] for row in rows),
            origins=tuple(row[5] for row in rows),
            feature_schema_version=feature_schema_version,
        )
    return DatasetBuildResult(datasets, excluded, missing_features, missing_snapshots)


def _aggregate_replays(results: tuple[ReplayTradingResult, ...]) -> dict[str, Any]:
    if not results:
        return {"sessions": 0, "metrics": {}}
    records = tuple(record for result in results for record in result.decisions)
    trades = tuple(trade for result in results for trade in result.trades)
    from ..replay.trading import _metrics

    skipped = sum(int(result.metrics["prediction_skipped_count"]) for result in results)
    return {"sessions": len(results), "metrics": _metrics(records, trades, skipped)}


def _opportunity_keys(results: tuple[ReplayTradingResult, ...]) -> set[tuple[str, str, str]]:
    return {
        (result.path.stem, record.prediction.timestamp_utc.isoformat(), record.decision.side.value)
        for result in results
        for record in result.decisions
        if record.decision.side is not DecisionSide.NONE
    }


def _origin_counts(datasets: dict[LabelSide, BinaryDataset]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for dataset in datasets.values():
        for origin in dataset.origins:
            counts[origin] = counts.get(origin, 0) + 1
    return dict(sorted(counts.items()))


def _evaluation_domain_audit(
    session_paths: tuple[Path, ...],
    baseline_replays: tuple[ReplayTradingResult, ...],
    candidate_replays: tuple[ReplayTradingResult, ...],
    *,
    target_points: float,
    stop_points: float,
) -> dict[str, Any]:
    """Prove that lifecycle scores compare the same chronological replay domain."""
    baseline_paths = tuple(result.path.resolve() for result in baseline_replays)
    candidate_paths = tuple(result.path.resolve() for result in candidate_replays)
    baseline_metrics = [result.metrics for result in baseline_replays]
    candidate_metrics = [result.metrics for result in candidate_replays]
    same_eligibility = (
        len(baseline_metrics) == len(candidate_metrics)
        and all(
            left.get("prediction_skipped_count") == right.get("prediction_skipped_count")
            and left.get("opportunities_evaluated") == right.get("opportunities_evaluated")
            for left, right in zip(baseline_metrics, candidate_metrics, strict=True)
        )
    )
    requested_paths = tuple(path.resolve() for path in session_paths)
    same_sessions = baseline_paths == candidate_paths == requested_paths
    evaluation_origins = {
        "SYNTHETIC": sum("synthetic" in path.as_posix().lower() for path in baseline_paths),
        "REAL": sum("synthetic" not in path.as_posix().lower() for path in baseline_paths),
    }
    comparable = bool(session_paths) and same_sessions and same_eligibility
    return {
        "comparable": comparable,
        "same_chronological_sessions": same_sessions,
        "same_feature_label_eligibility": same_eligibility,
        "identical_tp_sl": {"target_points": target_points, "stop_points": stop_points},
        "evaluation_origin_counts": evaluation_origins,
        "reason": "same_domain" if comparable else "evaluation_domain_mismatch",
    }


def _atomic_report(path: Path, report: dict[str, Any]) -> None:
    if path.exists():
        raise LearningError(f"comparison report already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex}")
    try:
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def mature(
    sessions: Iterable[str | Path],
    *,
    baseline_model: str | Path,
    model_root: str | Path = "models",
    report_root: str | Path = "runs",
    candidate_id: str,
    config: Config,
    seed: int = 7,
    origin_weights: dict[str, float] | None = None,
    experience_stores: Iterable[Any] = (),
    real_examples_since_previous_activation: int | None = None,
    feature_schema_version: str = FEATURE_SCHEMA_VERSION,
) -> MaturationResult:
    """Run candidate learning without mutating the active model or live process."""
    paths_by_session: dict[str, Path] = {}
    for path in sorted((Path(session) for session in sessions), key=lambda item: item.as_posix()):
        paths_by_session.setdefault(path.stem, path)
    session_paths = tuple(sorted(paths_by_session.values(), key=lambda item: item.as_posix()))
    labeled = []
    dataset_results = []
    for path in session_paths:
        try:
            result = process_recorded_session_labels(
                path,
                target_points=config.strategy.target_points,
                stop_points=config.strategy.stop_points,
                schema_version=feature_schema_version,
            )
            labeled.append(result)
            dataset_results.append(
                build_datasets(
                    result.snapshots,
                    result.labels.labels,
                    feature_schema_version=feature_schema_version,
                )
            )
        except (LabelingError, DatasetError, OSError, ValueError) as exc:
            raise LearningError(f"could not prepare session {path}: {exc}") from exc
    for store in experience_stores:
        try:
            dataset_results.append(
                store.dataset_result(feature_schema_version=feature_schema_version)
            )
        except (DatasetError, OSError, ValueError) as exc:
            raise LearningError(f"could not prepare accumulated experience: {exc}") from exc
    if not dataset_results:
        raise LearningError("at least one recorded session or experience store is required")
    if (
        real_examples_since_previous_activation is not None
        and real_examples_since_previous_activation < config.learning.minimum_real_experience
    ):
        raise LearningError("configured minimum REAL experience has not been reached")
    datasets = _merge_dataset_results(dataset_results)
    models = []
    for side in (LabelSide.LONG, LabelSide.SHORT):
        dataset = datasets.datasets[side]
        try:
            models.append(
                train_baseline(
                    dataset,
                    split_temporal(dataset),
                    seed=seed,
                    sample_weight_by_origin=origin_weights,
                )
            )
        except (DatasetError, ValueError) as exc:
            raise LearningError(f"cannot train {side.value}: {exc}") from exc
    registry = ModelRegistry(model_root)
    candidate_path = registry.register(
        models, datasets.datasets.values(), model_id=candidate_id
    )
    try:
        baseline = load_model_bundle(baseline_model)
        candidate = load_model_bundle(candidate_path)
    except Exception as exc:
        registry.archive(candidate_path, reason="evaluation_load_failed")
        raise LearningError(f"could not load evaluation model: {exc}") from exc
    def replay_model(model: Any) -> tuple[ReplayTradingResult, ...]:
        strategy = Strategy.for_model(
            config.strategy,
            config.exploration,
            model_maturity=getattr(model, "maturity", None),
        )
        return tuple(
            replay_trading(
                str(path),
                model,
                strategy,
                SimulatedExecution(
                    quantity=config.execution.quantity,
                    target_points=config.strategy.target_points,
                    stop_points=config.strategy.stop_points,
                ),
                speed="MAX",
                lifecycle=OpportunityLifecycle(config.exploration.post_exit_cooldown_seconds),
            )
            for path in session_paths
        )

    try:
        baseline_replays = replay_model(baseline)
        candidate_replays = replay_model(candidate)
    except Exception as exc:
        registry.archive(candidate_path, reason="evaluation_failed")
        raise LearningError(f"candidate evaluation failed: {exc}") from exc
    baseline_keys = _opportunity_keys(baseline_replays)
    candidate_keys = _opportunity_keys(candidate_replays)
    baseline_metadata = json.loads(
        (Path(baseline_model) / "metadata.json").read_text(encoding="utf-8")
    )
    unique_sessions = sorted(
        {session_id for result in datasets.datasets.values() for session_id in result.session_ids}
    )
    report = {
        "experience_schema_version": EXPERIENCE_SCHEMA_VERSION,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "feature_schema_version": feature_schema_version,
        "baseline_model_id": baseline.model_id,
        "candidate_model_id": candidate_id,
        "unique_sessions": len(unique_sessions),
        "session_ids": unique_sessions,
        "training_examples": {
            "LONG": datasets.long.sample_count,
            "SHORT": datasets.short.sample_count,
            "total": datasets.long.sample_count + datasets.short.sample_count,
        },
        "training_origin_counts": _origin_counts(datasets.datasets),
        "evaluation": {
            "baseline": {
                side.value: baseline_metadata["models"][side.value]["metrics"]
                for side in (LabelSide.LONG, LabelSide.SHORT)
            },
            "candidate": {model.side.value: model.metrics for model in models},
        },
        "replay": {
            "baseline": _aggregate_replays(baseline_replays),
            "candidate": _aggregate_replays(candidate_replays),
        },
        "opportunity_discovery": {
            "baseline_count": len(baseline_keys),
            "candidate_count": len(candidate_keys),
            "common_count": len(baseline_keys & candidate_keys),
            "candidate_only_count": len(candidate_keys - baseline_keys),
            "baseline_only_count": len(baseline_keys - candidate_keys),
        },
        "promotion_domain_audit": _evaluation_domain_audit(
            session_paths,
            baseline_replays,
            candidate_replays,
            target_points=config.strategy.target_points,
            stop_points=config.strategy.stop_points,
        ),
        "promotion": {},
        "origin_weights": origin_weights or {"REAL": 1.0, "HISTORICAL": 1.0, "SYNTHETIC": 1.0},
    }
    try:
        evaluation = compare_reports(
            {
                "evaluation": report["evaluation"]["baseline"],
                "replay": report["replay"]["baseline"],
            },
            {
                "evaluation": report["evaluation"]["candidate"],
                "replay": report["replay"]["candidate"],
            },
            minimum_improvement=config.learning.minimum_score_improvement,
            severe_regression_tolerance=config.learning.severe_regression_tolerance,
        )
    except Exception as exc:
        registry.archive(candidate_path, reason="comparison_failed")
        raise LearningError(f"candidate comparison failed: {exc}") from exc
    if not report["promotion_domain_audit"]["comparable"]:
        evaluation = PromotionEvaluation(
            0.0,
            0.0,
            0.0,
            "ARCHIVE",
            "evaluation_domain_mismatch",
        )
    if evaluation.action == "PROMOTE":
        try:
            registry.activate(
                candidate_path,
                reason=evaluation.reason,
                score=evaluation.candidate_score,
                real_examples=real_examples_since_previous_activation or 0,
                evaluation=evaluation.to_dict(),
            )
        except Exception as exc:
            registry.archive(
                candidate_path,
                reason="activation_failed",
                evaluation=evaluation.to_dict(),
            )
            raise LearningError(f"candidate activation failed: {exc}") from exc
    else:
        registry.archive(
            candidate_path,
            reason=evaluation.reason,
            score=evaluation.candidate_score,
            evaluation=evaluation.to_dict(),
        )
    report["promotion"] = {
        **evaluation.to_dict(),
        "promoted": evaluation.action == "PROMOTE",
        "candidate_id": candidate_id,
        "predecessor_active_id": baseline.model_id,
        "real_examples_since_previous_activation": real_examples_since_previous_activation or 0,
    }
    report["promotion"]["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    report_path = Path(report_root) / f"sn1per_{candidate_id}_comparison.json"
    _atomic_report(report_path, report)
    return MaturationResult(candidate_path, report_path, report)
