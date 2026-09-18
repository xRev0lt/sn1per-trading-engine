"""Prospective REAL session accumulation and readiness diagnostics."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from threading import Event
from typing import Any

from ..adapters.mt5 import Mt5Adapter, SessionContextResolution
from ..experience import ExperienceStore
from ..features import FeatureEngine, SessionContext
from .calendar import B3WinTradingCalendar, apply_market_session
from .recorder import TickRecorder, tick_to_market_event


def _safe_session_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "unresolved"


def _metadata(resolution: SessionContextResolution, symbol: str) -> dict[str, Any]:
    return {
        "native_session_id": resolution.session_id,
        "symbol": symbol,
        "session_open_utc": resolution.session_open_utc.isoformat()
        if resolution.session_open_utc
        else None,
        "session_close_utc": resolution.session_close_utc.isoformat()
        if resolution.session_close_utc
        else None,
        "source": resolution.source,
        "provenance": resolution.provenance,
        "quality_flags": sorted(resolution.quality_flags),
    }


def accumulate_real(
    adapter: Mt5Adapter,
    *,
    symbol: str,
    data_dir: str | Path,
    max_ticks: int | None = None,
    duration_seconds: float | None = None,
    poll_interval: float = 0.1,
    market_calendar: B3WinTradingCalendar | None = None,
) -> dict[str, Any]:
    """Collect ticks, using explicit market sessions for feature semantics."""
    root = Path(data_dir)
    recorder = TickRecorder(root)
    stop_event = Event()
    events: list[Any] = []
    stores: dict[str, ExperienceStore] = {}
    engines: dict[str, FeatureEngine] = {}
    observed: dict[str, dict[str, Any]] = {}
    storage_by_context: dict[tuple[str, str], str] = {}
    rejected = Counter()
    last_context: str | None = None

    def flush(storage_id: str | None, *, complete: bool) -> None:
        if storage_id is None or not events:
            return
        engine = engines[storage_id]
        engine.finish_session()
        record = observed[storage_id]
        record["last_timestamp_utc"] = events[-1].timestamp_utc.isoformat()
        record["event_count"] = len(events)
        record["complete"] = complete
        recorder.record(
            events,
            symbol=symbol,
            session_id=storage_id,
            interrupted=not complete,
            origin="REAL",
        )
        stores[storage_id].record_session_metadata(record)
        events.clear()

    for tick in adapter.stream_ticks(
        symbol,
        stop_event=stop_event,
        poll_interval=poll_interval,
        max_ticks=max_ticks,
        duration_seconds=duration_seconds,
    ):
        event = tick_to_market_event(tick, len(events))
        resolution = SessionContextResolution(
            tick.session_id,
            tick.session_open_utc,
            tick.session_close_utc,
            tick.session_source or "unavailable",
            tick.session_provenance or "unavailable",
            tick.session_quality_flags,
        )
        valid = resolution.valid
        if not valid:
            rejected.update(resolution.quality_flags or {"invalid:session_context"})
            continue
        native_id = resolution.session_id
        assert native_id is not None
        market_resolution = None
        if market_calendar is not None:
            market_resolution = market_calendar.resolve(symbol, event.timestamp_utc)
            if market_resolution is None:
                rejected["invalid:market_trading_session"] += 1
                continue
            event = apply_market_session(event, market_resolution)
        market_id = market_resolution.session_id if market_resolution else "native"
        context_key = (native_id, market_id)
        storage_id = storage_by_context.setdefault(
            context_key,
            (
                f"{_safe_session_id(native_id)}-{_safe_session_id(market_id)}-segment-"
                f"{event.timestamp_utc.strftime('%Y%m%dT%H%M%S%fZ')}"
            ),
        )
        if last_context is not None and storage_id != last_context:
            flush(last_context, complete=True)
            events.clear()
        if storage_id not in stores:
            stores[storage_id] = ExperienceStore(
                root, session_id=storage_id, origin="REAL", load_existing=False
            )
            effective_open = event.session_open_utc
            effective_close = event.session_close_utc
            if effective_open is None or effective_close is None:
                raise ValueError("valid session context is required for accumulation")
            engines[storage_id] = FeatureEngine(
                "features-v1",
                session_context=SessionContext(
                    effective_open,
                    effective_close,
                    source=event.session_source or resolution.source,
                ),
                session_id=storage_id,
            )
            observed[storage_id] = {
                **_metadata(resolution, symbol),
                "broker_session_id": event.broker_session_id,
                "broker_session_open_utc": event.broker_session_open_utc.isoformat()
                if event.broker_session_open_utc
                else None,
                "broker_session_close_utc": event.broker_session_close_utc.isoformat()
                if event.broker_session_close_utc
                else None,
                "market_session_id": event.market_session_id or event.session_id,
                "market_session_open_utc": event.market_session_open_utc.isoformat()
                if event.market_session_open_utc
                else event.session_open_utc.isoformat(),
                "market_session_close_utc": event.market_session_close_utc.isoformat()
                if event.market_session_close_utc
                else event.session_close_utc.isoformat(),
                "market_session_source": event.market_session_source or event.session_source,
                "market_session_provenance": event.market_session_provenance
                or event.session_provenance,
                "broker_market_divergence": "session_semantics:broker_market_divergence"
                in event.flags,
                "storage_session_id": storage_id,
                "first_timestamp_utc": event.timestamp_utc.isoformat(),
                "last_timestamp_utc": None,
                "event_count": 0,
                "complete": False,
            }
            stores[storage_id].record_session_metadata(observed[storage_id])
        snapshot = engines[storage_id].update(event)
        stores[storage_id].record_market_event(event)
        stores[storage_id].record_feature_snapshot(snapshot)
        events.append(event)
        last_context = storage_id
    final_complete = False
    if last_context is not None and events:
        market_close = observed[last_context].get("market_session_close_utc")
        final_complete = bool(
            market_close and events[-1].timestamp_utc.isoformat() >= str(market_close)
        )
    flush(last_context, complete=final_complete)
    return {
        "sessions_observed": len(observed),
        "events_recorded": sum(int(item["event_count"]) for item in observed.values()),
        "rejected_events": sum(rejected.values()),
        "rejection_reasons": dict(sorted(rejected.items())),
        "sessions": sorted(observed.values(), key=lambda item: str(item["storage_session_id"])),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    result = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                result.append(value)
    return result


def analyze_real_accumulation(data_dir: str | Path = "data") -> dict[str, Any]:
    """Produce an incremental, non-mutating REAL accumulation report."""
    root = Path(data_dir) / "experience"
    metadata = _read_jsonl(root / "session_metadata.jsonl")
    events = _read_jsonl(root / "market_events.jsonl")
    snapshots = _read_jsonl(root / "feature_snapshots.jsonl")
    storage_to_native = {
        str(item.get("storage_session_id")): str(item.get("native_session_id"))
        for item in metadata
        if item.get("storage_session_id") and item.get("native_session_id")
    }
    native_ids = set(storage_to_native.values())
    metadata_by_native: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in metadata:
        native_id = item.get("native_session_id")
        if native_id:
            metadata_by_native[str(native_id)].append(item)
    by_session: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"events": 0, "valid_context_events": 0, "snapshots": 0, "valid_snapshots": 0}
    )
    for event in events:
        if event.get("origin") != "REAL" or (
            str(event.get("session_id_context")) not in native_ids
            and str(event.get("session_id")) not in storage_to_native
        ):
            continue
        key = str(
            event.get("session_id_context")
            or storage_to_native.get(str(event.get("session_id")))
            or "unknown"
        )
        item = by_session[key]
        item["events"] += 1
        if (
            event.get("session_id_context")
            and event.get("session_open_utc")
            and event.get("session_close_utc")
            and not event.get("session_quality_flags")
        ):
            item["valid_context_events"] += 1
    for snapshot in snapshots:
        if (
            snapshot.get("origin") != "REAL"
            or str(snapshot.get("session_id")) not in storage_to_native
        ):
            continue
        item = by_session[storage_to_native[str(snapshot.get("session_id"))]]
        item["snapshots"] += 1
        if "missing:session_context" not in snapshot.get("quality_flags", []):
            item["valid_snapshots"] += 1
    buckets = Counter()
    regimes = Counter()
    collected_timestamps = [
        str(event["timestamp_utc"])
        for event in events
        if event.get("origin") == "REAL"
        and (
            str(event.get("session_id_context")) in native_ids
            or str(event.get("session_id")) in storage_to_native
        )
        and event.get("timestamp_utc")
    ]
    for snapshot in snapshots:
        if (
            snapshot.get("origin") != "REAL"
            or str(snapshot.get("session_id")) not in storage_to_native
        ):
            continue
        features = snapshot.get("features", {})
        if "normalized_session_progress" in features:
            bucket = min(9, max(0, int(float(features["normalized_session_progress"]) * 10)))
            buckets[f"{bucket / 10:.1f}-{(bucket + 1) / 10:.1f}"] += 1
        regime = snapshot.get("context_features", {}).get("liquidity_activity_regime")
        if regime:
            regimes[str(regime)] += 1
    complete = []
    for items in metadata_by_native.values():
        for item in items:
            if item.get("complete") is not True:
                continue
            last = item.get("last_timestamp_utc")
            close = item.get("market_session_close_utc") or item.get("session_close_utc")
            if last and close and last >= close:
                complete.append(item)
                break
    valid = [
        item
        for item in complete
        if not any(
            segment.get("quality_flags")
            for segment in metadata_by_native[item["native_session_id"]]
        )
    ]
    signatures = sorted(
        {
            (
                item.get("symbol"),
                item.get("source"),
                item.get("provenance"),
                item.get("session_open_utc"),
                item.get("session_close_utc"),
            )
            for item in metadata
        }
    )
    complete_dates = {
        str(item.get("market_session_open_utc") or item.get("session_open_utc", ""))[:10]
        for item in valid
        if item.get("session_open_utc")
    }
    readiness = {
        "minimum_complete_valid_sessions": 10,
        "complete_valid_sessions": len(valid),
        "context_coverage_percent": (100.0 * len(valid) / len(complete)) if complete else 0.0,
        "multiple_market_days": len(complete_dates) >= 2,
        "progress_bucket_count": len(buckets),
        "minimum_progress_bucket_count": 5,
        "regime_count": len(regimes),
        "minimum_regime_count": 2,
    }
    ready = (
        len(valid) >= 10
        and readiness["context_coverage_percent"] >= 99.999
        and readiness["multiple_market_days"]
        and len(buckets) >= 5
        and len(regimes) >= 2
    )
    return {
        "schema_version": "real-accumulation-v1",
        "status": "READY" if ready else "ACCUMULATING",
        "ready_for_intraday_context_v1_experiment": ready,
        "readiness_gate": readiness,
        "data_root": str(Path(data_dir)),
        "period": {
            "first_timestamp_utc": min(collected_timestamps, default=None),
            "last_timestamp_utc": max(collected_timestamps, default=None),
        },
        "sessions_observed": len(metadata_by_native),
        "sessions_complete": len(complete),
        "sessions_complete_valid": len(valid),
        "context_coverage_percent": (100.0 * len(valid) / len(complete)) if complete else 0.0,
        "events_by_session": dict(
            sorted((key, value["events"]) for key, value in by_session.items())
        ),
        "snapshots_valid": sum(item["valid_snapshots"] for item in by_session.values()),
        "progress_buckets": dict(sorted(buckets.items())),
        "regimes": dict(sorted(regimes.items())),
        "rejected_sessions": [item for item in metadata if item.get("quality_flags")],
        "metadata_signatures": [list(signature) for signature in signatures],
        "metadata_drift": {
            "signature_count": len(signatures),
            "drift_detected": len(signatures) > 1,
        },
    }
