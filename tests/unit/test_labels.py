from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sn1per.cli import app
from sn1per.domain import MarketEvent
from sn1per.labels import (
    LABEL_SCHEMA_VERSION,
    LabelOutcome,
    LabelSide,
    OfflineLabeler,
    process_recorded_session_labels,
)
from sn1per.market.recorder import TickRecorder


def _event(
    index: int,
    *,
    bid: float,
    ask: float,
    last: float | None = None,
    sequence: int | None = None,
) -> MarketEvent:
    timestamp = datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc) + timedelta(seconds=index)
    return MarketEvent(
        timestamp_utc=timestamp,
        bid=bid,
        ask=ask,
        last=(bid + ask) / 2 if last is None else last,
        volume=1,
        source_sequence=index if sequence is None else sequence,
        symbol_context="WING27",
    )


@pytest.mark.parametrize(
    ("side", "future_bid", "future_ask", "expected"),
    [
        (LabelSide.LONG, 151, 152, LabelOutcome.TP),
        (LabelSide.LONG, 74, 75, LabelOutcome.SL),
        (LabelSide.SHORT, 48, 49, LabelOutcome.TP),
        (LabelSide.SHORT, 123, 124, LabelOutcome.SL),
    ],
)
def test_long_and_short_barriers_use_executable_prices(
    side: LabelSide,
    future_bid: float,
    future_ask: float,
    expected: LabelOutcome,
) -> None:
    events = [_event(0, bid=99, ask=101), _event(1, bid=future_bid, ask=future_ask)]

    result = OfflineLabeler().label(events, candidate_indices=[0])
    label = next(item for item in result.labels if item.side is side)

    assert label.outcome is expected
    assert label.label_schema_version == LABEL_SCHEMA_VERSION
    assert label.outcome_timestamp_utc == events[1].timestamp_utc
    assert label.time_to_outcome_seconds == 1
    if side is LabelSide.LONG:
        assert (label.entry_price, label.target_price, label.stop_price) == (101, 151, 76)
    else:
        assert (label.entry_price, label.target_price, label.stop_price) == (99, 49, 124)


def test_unresolved_and_ambiguous_outcomes_are_explicit() -> None:
    unresolved = OfflineLabeler().label(
        [_event(0, bid=99, ask=101), _event(1, bid=110, ask=111)], candidate_indices=[0]
    )
    assert all(label.outcome is LabelOutcome.UNRESOLVED for label in unresolved.labels)
    assert all(label.outcome_timestamp_utc is None for label in unresolved.labels)

    ambiguous = OfflineLabeler().label(
        [_event(0, bid=99, ask=101), _event(1, bid=48, ask=152)], candidate_indices=[0]
    )
    assert all(label.outcome is LabelOutcome.AMBIGUOUS for label in ambiguous.labels)
    assert all(label.time_to_outcome_seconds is None for label in ambiguous.labels)

    same_timestamp = _event(1, bid=151, ask=152)
    same_timestamp_opposite = _event(1, bid=48, ask=49, sequence=2)
    tied = OfflineLabeler().label(
        [_event(0, bid=99, ask=101), same_timestamp, same_timestamp_opposite],
        candidate_indices=[0],
    )
    assert all(label.outcome is LabelOutcome.AMBIGUOUS for label in tied.labels)


def test_labeling_is_deterministic_and_last_event_is_not_eligible() -> None:
    events = [_event(0, bid=99, ask=101), _event(1, bid=151, ask=152)]
    first = OfflineLabeler().label(events)
    second = OfflineLabeler().label(events)

    assert first == second
    assert first.candidate_timestamp_count == 1
    assert len(first.labels) == 2
    assert all(label.timestamp_utc == events[0].timestamp_utc for label in first.labels)


def test_feature_ready_pipeline_excludes_warmup_and_reports_counts(tmp_path: Path) -> None:
    start = datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc)
    events = [
        MarketEvent(
            timestamp_utc=start + timedelta(seconds=index),
            bid=99 + index,
            ask=101 + index,
            last=100 + index,
            volume=10 + index,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(60)
    ]
    path = TickRecorder(tmp_path).record(events, symbol="WING27", session_id="labels-test").path

    first = process_recorded_session_labels(path)
    second = process_recorded_session_labels(path)

    assert first == second
    assert first.feature_snapshot_count == 60
    assert first.labels.eligible_timestamp_count == 9
    assert len(first.labels.labels) == 18
    assert first.labels.outcome_counts[LabelOutcome.UNRESOLVED.value] == 18

    result = CliRunner().invoke(app, ["labels-diagnostic", str(path)])
    assert result.exit_code == 0
    assert '"eligible_timestamp_count": 9' in result.stdout
