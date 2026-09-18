"""End-to-end raw events → causal features → eligible offline labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..domain import FeatureSnapshot, MarketEvent
from ..features import FeatureEngine, SessionContext
from ..features.schema import FEATURE_SCHEMA_VERSION, feature_schema
from ..market.source import MarketSourceError, recorded_events
from .labeler import LabelingError, LabelingResult, OfflineLabeler


@dataclass(frozen=True, slots=True)
class RecordedLabelResult:
    path: Path
    labels: LabelingResult
    feature_snapshot_count: int
    events: tuple[MarketEvent, ...]
    snapshots: tuple[FeatureSnapshot, ...]


def process_recorded_session_labels(
    path: str | Path,
    *,
    target_points: float = 50,
    stop_points: float = 25,
    limit: int | None = None,
    schema_version: str = FEATURE_SCHEMA_VERSION,
) -> RecordedLabelResult:
    """Compute causal features, then label only fully warmed-up timestamps."""
    try:
        events = tuple(recorded_events(path, limit))
        schema = feature_schema(schema_version)
        session_context = _session_context(events)
        engine = FeatureEngine(schema_version, session_context=session_context)
        snapshots = tuple(engine.update(event) for event in events)
        ready_indices = [
            index
            for index, snapshot in enumerate(snapshots[:-1])
            if snapshot.feature_schema_version == schema.version
            and set(schema.names).issubset(snapshot.numeric_features)
        ]
        labels = OfflineLabeler(
            target_points, stop_points, session_id=Path(path).stem
        ).label(events, ready_indices)
    except (MarketSourceError, LabelingError, ValueError) as exc:
        raise LabelingError(str(exc)) from exc
    return RecordedLabelResult(
        path=Path(path),
        labels=labels,
        feature_snapshot_count=len(snapshots),
        events=events,
        snapshots=snapshots,
    )


def _session_context(events: tuple[MarketEvent, ...]) -> SessionContext | None:
    """Use persisted exchange context when a recording contains it."""
    if not events or events[0].session_open_utc is None:
        return None
    close = events[0].session_close_utc
    if close is None:
        return None
    return SessionContext(
        events[0].session_open_utc,
        close,
        source="persisted",
    )
