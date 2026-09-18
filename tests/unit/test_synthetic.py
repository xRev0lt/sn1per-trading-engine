from datetime import datetime, timedelta, timezone

import polars as pl

from sn1per.domain import MarketEvent
from sn1per.features.offline import process_recorded_session
from sn1per.labels import process_recorded_session_labels
from sn1per.market.recorder import TickRecorder
from sn1per.market.synthetic import (
    SYNTHETIC_CALIBRATION_SCHEMA_VERSION,
    calibrate_session,
    generate_events,
    persist_synthetic_session,
)


def _real_events(count: int = 240) -> list[MarketEvent]:
    start = datetime(2026, 8, 31, 12, tzinfo=timezone.utc)
    return [
        MarketEvent(
            timestamp_utc=start + timedelta(milliseconds=100 * index),
            bid=100 + index,
            ask=101 + index,
            last=100.5 + index,
            volume=10 + index % 4,
            source_sequence=index,
            symbol_context="WING27",
        )
        for index in range(count)
    ]


def test_synthetic_generation_is_deterministic_and_passes_production_paths(tmp_path) -> None:
    real_path = (
        TickRecorder(tmp_path / "real")
        .record(_real_events(), symbol="WING27", session_id="real")
        .path
    )
    calibration = calibrate_session(real_path)
    first_trace: list[tuple[str, int]] = []
    first = generate_events(calibration, tick_count=200, seed=7, selection_trace=first_trace)
    second = generate_events(calibration, tick_count=200, seed=7)
    different = generate_events(calibration, tick_count=200, seed=8)
    metadata = persist_synthetic_session(
        first,
        calibration,
        data_dir=tmp_path / "output",
        session_id="synthetic-7",
        seed=7,
    )

    assert calibration.schema_version == SYNTHETIC_CALIBRATION_SCHEMA_VERSION
    assert calibration.mean_log_return > 0
    assert any(calibration.temporal_blocks_by_regime.values())
    assert first_trace
    assert all(
        index < len(calibration.temporal_blocks_by_regime[regime])
        for regime, index in first_trace
    )
    assert first == second
    assert first != different
    real_values = [(event.bid, event.ask, event.last) for event in _real_events()]
    generated_values = [(event.bid, event.ask, event.last) for event in first]
    real_windows = {tuple(real_values[index : index + 10]) for index in range(len(real_values) - 9)}
    assert not any(
        tuple(generated_values[index : index + 10]) in real_windows
        for index in range(len(generated_values) - 9)
    )
    assert all(
        event.timestamp_utc < first[index + 1].timestamp_utc
        for index, event in enumerate(first[:-1])
    )
    assert all(event.bid <= event.ask for event in first)
    assert all(event.source_sequence == index for index, event in enumerate(first))
    assert metadata.origin == "SYNTHETIC"
    assert pl.read_parquet(metadata.path)["origin"].unique().to_list() == ["SYNTHETIC"]
    assert len(process_recorded_session(metadata.path).snapshots) == 200
    labels = process_recorded_session_labels(metadata.path)
    assert labels.feature_snapshot_count == 200
