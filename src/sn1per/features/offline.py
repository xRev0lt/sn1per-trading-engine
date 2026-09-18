"""Offline feature diagnostics over a recorded T2 Parquet session."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..domain import FeatureSnapshot
from ..market.source import recorded_events
from .context import SessionContext, TimeBaseline
from .engine import FeatureEngine
from .schema import FEATURE_SCHEMA_VERSION


class OfflineFeatureError(ValueError):
    """Raised when a recorded tick session cannot be processed."""


@dataclass(frozen=True, slots=True)
class OfflineFeatureResult:
    path: Path
    snapshots: tuple[FeatureSnapshot, ...]

    @property
    def first_timestamp_utc(self) -> datetime:
        return self.snapshots[0].timestamp_utc

    @property
    def last_timestamp_utc(self) -> datetime:
        return self.snapshots[-1].timestamp_utc

    @property
    def feature_counts(self) -> dict[str, int]:
        names = {name for snapshot in self.snapshots for name in snapshot.numeric_features}
        return {
            name: sum(name in snapshot.numeric_features for snapshot in self.snapshots)
            for name in sorted(names)
        }


def process_recorded_session(
    path: str | Path,
    limit: int | None = None,
    *,
    schema_version: str = FEATURE_SCHEMA_VERSION,
    session_context: SessionContext | None = None,
    time_baseline: TimeBaseline | None = None,
    session_id: str | None = None,
) -> OfflineFeatureResult:
    """Process a T2 session through the same incremental engine used by live code."""
    session_path = Path(path)
    try:
        events = iter(recorded_events(session_path, limit))
        first = next(events, None)
        if first is None:
            raise OfflineFeatureError("recorded session contains no ticks")
        effective_context = session_context
        if effective_context is None and first.session_open_utc and first.session_close_utc:
            effective_context = SessionContext(
                first.session_open_utc, first.session_close_utc, source="persisted"
            )
        engine = FeatureEngine(
            schema_version,
            session_context=effective_context,
            time_baseline=time_baseline,
            session_id=session_id,
        )
        snapshots = tuple(engine.update(event) for event in (first, *events))
        engine.finish_session()
    except (OSError, ValueError) as exc:
        if isinstance(exc, OfflineFeatureError):
            raise
        raise OfflineFeatureError(str(exc)) from exc
    if not snapshots:
        raise OfflineFeatureError("recorded session contains no ticks")
    return OfflineFeatureResult(path=session_path, snapshots=snapshots)
