"""Deterministic coverage analysis for immutable recorded market sessions."""

from __future__ import annotations

from datetime import timezone
from pathlib import Path

import polars as pl

from ..features import FEATURE_NAMES
from ..labels import LabelOutcome, LabelSide, process_recorded_session_labels
from ..ml import DatasetError, build_datasets, split_temporal
from .source import RAW_TICK_COLUMNS, recorded_events

COVERAGE_SCHEMA_VERSION = "coverage-v0"
MAX_IN_MEMORY_ANALYSIS_TICKS = 100_000


def _empty_labels() -> dict[str, dict[str, int]]:
    return {
        side.value: {outcome.value: 0 for outcome in LabelOutcome}
        for side in (LabelSide.LONG, LabelSide.SHORT)
    }


def _session_report(path: Path, target_points: float, stop_points: float) -> dict[str, object]:
    report: dict[str, object] = {
        "session_id": path.stem,
        "file": path.name,
        "symbols": [],
        "origin": "REAL",
        "tick_count": 0,
        "first_timestamp_utc": None,
        "last_timestamp_utc": None,
        "duration_seconds": 0.0,
        "chronological_integrity": False,
        "duplicate_timestamp_count": 0,
        "duplicate_source_sequence_count": 0,
        "source_sequence_issue_count": 0,
        "feature_ready_snapshot_count": 0,
        "label_counts": _empty_labels(),
        "supervised_examples": {"LONG": 0, "SHORT": 0, "total": 0},
        "temporal_train_validation_test_possible": False,
        "integrity_issues": [],
        "analysis_status": "NOT_ANALYZED",
        "analysis_issue": None,
    }
    issues: list[str] = []
    try:
        frame = pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        report["integrity_issues"] = [f"read_error:{type(exc).__name__}"]
        return report
    missing = [column for column in RAW_TICK_COLUMNS if column not in frame.columns]
    if missing:
        report["integrity_issues"] = [f"missing_column:{column}" for column in missing]
        return report
    timestamps = [value for value in frame.get_column("timestamp_utc").to_list()]
    symbols = sorted({str(value) for value in frame.get_column("symbol").to_list()})
    origins = (
        sorted({str(value) for value in frame.get_column("origin").to_list()})
        if "origin" in frame.columns
        else ["REAL"]
    )
    sequences = [
        value for value in frame.get_column("source_sequence").to_list() if value is not None
    ]
    duplicate_timestamps = len(timestamps) - len(set(timestamps))
    duplicate_sequences = len(sequences) - len(set(sequences))
    sequence_issues = sum(value != index for index, value in enumerate(sequences))
    chronological = all(
        timestamps[index] >= timestamps[index - 1] for index in range(1, len(timestamps))
    )
    if not chronological:
        issues.append("timestamps_not_chronological")
    if len(symbols) != 1:
        issues.append("multiple_symbols")
    if duplicate_timestamps:
        issues.append("duplicate_timestamps")
    if duplicate_sequences:
        issues.append("duplicate_source_sequences")
    if sequence_issues:
        issues.append("non_contiguous_source_sequences")
    report.update(
        {
            "symbols": symbols,
            "origin": origins[0] if len(origins) == 1 else origins,
            "tick_count": frame.height,
            "first_timestamp_utc": timestamps[0].astimezone(timezone.utc).isoformat()
            if timestamps
            else None,
            "last_timestamp_utc": timestamps[-1].astimezone(timezone.utc).isoformat()
            if timestamps
            else None,
            "duration_seconds": (timestamps[-1] - timestamps[0]).total_seconds()
            if timestamps
            else 0.0,
            "chronological_integrity": chronological and not issues,
            "duplicate_timestamp_count": duplicate_timestamps,
            "duplicate_source_sequence_count": duplicate_sequences,
            "source_sequence_issue_count": sequence_issues,
        }
    )
    fatal_issues = [issue for issue in issues if issue != "duplicate_timestamps"]
    if fatal_issues:
        report["integrity_issues"] = issues
        return report
    if frame.height > MAX_IN_MEMORY_ANALYSIS_TICKS:
        from .profile import profile_session

        streamed = profile_session(path, target_points=target_points, stop_points=stop_points)
        report.update(
            {
                "feature_ready_snapshot_count": streamed["feature_ready_snapshot_count"],
                "label_counts": streamed["label_counts"],
                "supervised_examples": streamed["supervised_examples"],
                "temporal_train_validation_test_possible": all(
                    int(streamed["supervised_examples"][side]) >= 3 for side in ("LONG", "SHORT")
                ),
                "analysis_status": "STREAMED",
                "analysis_issue": None,
            }
        )
        report["integrity_issues"] = issues
        return report
    try:
        list(recorded_events(path))
        labeled = process_recorded_session_labels(
            path, target_points=target_points, stop_points=stop_points
        )
        ready = sum(
            set(FEATURE_NAMES).issubset(snapshot.numeric_features) for snapshot in labeled.snapshots
        )
        label_counts = _empty_labels()
        for label in labeled.labels.labels:
            label_counts[label.side.value][label.outcome.value] += 1
        report.update(
            {
                "feature_ready_snapshot_count": ready,
                "label_counts": label_counts,
                "analysis_status": "ANALYZED",
            }
        )
        datasets = build_datasets(labeled.snapshots, labeled.labels.labels)
        examples = {
            "LONG": datasets.long.sample_count,
            "SHORT": datasets.short.sample_count,
        }
        examples["total"] = examples["LONG"] + examples["SHORT"]
        possible = all(_can_split(dataset) for dataset in (datasets.long, datasets.short))
        report.update(
            {
                "supervised_examples": examples,
                "temporal_train_validation_test_possible": possible,
            }
        )
    except (DatasetError, OSError, ValueError) as exc:
        report["analysis_status"] = "ANALYSIS_ERROR"
        report["analysis_issue"] = f"processing_error:{type(exc).__name__}"
    report["integrity_issues"] = issues
    return report


def _can_split(dataset: object) -> bool:
    try:
        split_temporal(dataset)  # type: ignore[arg-type]
    except DatasetError:
        return False
    return True


def analyze_coverage(
    data_dir: str | Path = "data", *, target_points: float = 50, stop_points: float = 25
) -> dict[str, object]:
    """Summarize all recorded sessions without changing their files."""
    root = Path(data_dir)
    paths = tuple(sorted(root.glob("raw/ticks/**/*.parquet"), key=lambda path: path.as_posix()))
    sessions = tuple(_session_report(path, target_points, stop_points) for path in paths)
    session_ids = sorted({str(session["session_id"]) for session in sessions})
    symbols = sorted(
        {symbol for session in sessions for symbol in session["symbols"]}  # type: ignore[union-attr]
    )
    labels = _empty_labels()
    supervised = {"LONG": 0, "SHORT": 0, "total": 0}
    for session in sessions:
        for side in labels:
            for outcome in labels[side]:
                labels[side][outcome] += session["label_counts"][side][outcome]  # type: ignore[index]
        for side in ("LONG", "SHORT", "total"):
            supervised[side] += session["supervised_examples"][side]  # type: ignore[index]
    return {
        "schema_version": COVERAGE_SCHEMA_VERSION,
        "data_root": root.name or ".",
        "unique_sessions": len(session_ids),
        "session_files": len(sessions),
        "symbols": symbols,
        "total_ticks": sum(int(session["tick_count"]) for session in sessions),
        "label_counts": labels,
        "supervised_examples": supervised,
        "temporal_train_validation_test_possible": bool(sessions)
        and all(session["temporal_train_validation_test_possible"] for session in sessions),
        "sessions": list(sessions),
    }
