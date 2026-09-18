"""Bounded, read-only projection of Sn1per operational telemetry."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import pstdev
from typing import Any

from ..config import load_config
from ..domain import MarketEvent
from ..market.source import recorded_events
from ..market_learning import ExperienceMemory, StateOutcomeObservation, build_market_states
from ..status import StatusBridge, liveness_state


def _tail_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    """Read only the last bounded records; never scan a complete history file."""
    if limit <= 0 or not path.is_file():
        return []
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            remaining = min(handle.tell(), max(4096, limit * 2048))
            handle.seek(-remaining, 2)
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _age(payload: dict[str, Any]) -> float | None:
    try:
        return max(0.0, datetime.now(timezone.utc).timestamp() - float(payload["heartbeat_epoch"]))
    except (KeyError, TypeError, ValueError):
        return None


def _market_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [
        record
        for record in records
        if all(
            isinstance(record.get(key), (int, float)) and math.isfinite(record[key])
            for key in ("bid", "ask", "last")
        )
    ]
    if not valid:
        return {}
    latest = valid[-1]
    prices = [float(record["last"]) for record in valid]
    volumes = [
        record.get("volume")
        if isinstance(record.get("volume"), (int, float)) and math.isfinite(record["volume"])
        else 0
        for record in valid
    ]
    weighted_volume = sum(volume for volume in volumes if volume > 0)
    vwap = (
        sum(price * volume for price, volume in zip(prices, volumes) if volume > 0)
        / weighted_volume
        if weighted_volume
        else None
    )
    returns = [prices[index] - prices[index - 1] for index in range(1, len(prices))]

    def ema(period: int) -> float | None:
        alpha = 2 / (period + 1)
        result = prices[0]
        for price in prices[1:]:
            result = alpha * price + (1 - alpha) * result
        return result

    timestamps = []
    for record in valid:
        try:
            timestamps.append(datetime.fromisoformat(str(record["timestamp_utc"])))
        except (KeyError, TypeError, ValueError):
            timestamps.append(None)
    elapsed = (
        (timestamps[-1] - timestamps[0]).total_seconds()
        if timestamps[0] is not None and timestamps[-1] is not None
        else 0
    )
    return {
        "bid": latest["bid"],
        "ask": latest["ask"],
        "last": latest["last"],
        "spread": float(latest["ask"]) - float(latest["bid"]),
        "vwap": vwap,
        "ema_9": ema(9),
        "ema_20": ema(20),
        "ema_50": ema(50),
        "volatility": pstdev(returns) if len(returns) > 1 else None,
        "volume": latest.get("volume"),
        "momentum": prices[-1] - prices[0] if len(prices) > 1 else None,
        "velocity": (prices[-1] - prices[0]) / elapsed if elapsed > 0 else None,
        "flags": latest.get("flags"),
    }


def _operation_rows(
    records: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    stages = {
        "NO_OPPORTUNITY": "NONE",
        "BLOCKED_POSITION": "BLOCKED",
        "REJECTED": "REJECTED",
        "ACCEPTED": "ACCEPTED",
        "CLOSED": "CLOSED",
    }

    def matched(items: list[dict[str, Any]], record: dict[str, Any]) -> dict[str, Any]:
        prediction_id = record.get("prediction_id")
        timestamp = record.get("decision_timestamp_utc", record.get("timestamp_utc"))
        matches = [
            item
            for item in items
            if (
                item.get("prediction_id") == prediction_id
                if prediction_id
                else timestamp is not None
                and item.get("timestamp_utc") == timestamp
                and item.get("model_id") == record.get("model_id")
            )
        ]
        return matches[0] if len(matches) == 1 else {}

    for record in records:
        decision = matched(decisions, record)
        prediction = matched(predictions, record)
        p_long = record.get("p_long", prediction.get("p_long"))
        p_short = record.get("p_short", prediction.get("p_short"))
        edge = (
            float(p_long) - float(p_short)
            if isinstance(p_long, (int, float)) and isinstance(p_short, (int, float))
            else None
        )
        rows.append(
            {
                "timestamp": record.get(
                    "decision_timestamp_utc",
                    decision.get("timestamp_utc", record.get("timestamp_utc")),
                ),
                "prediction_id": record.get("prediction_id", prediction.get("prediction_id")),
                "stage": stages.get(str(record.get("status")), "DECISION"),
                "side": decision.get("side", record.get("side")),
                "p_long": p_long,
                "p_short": p_short,
                "edge": edge,
                "eligibility": (
                    decision.get("side") in {"LONG", "SHORT"}
                    if decision.get("side") is not None
                    else None
                ),
                "execution_attempted": record.get("submission_attempted"),
                "quantity": record.get("quantity", record.get("requested_quantity")),
                "cycle_id": (record.get("diagnostics") or {}).get("cycle_id"),
                "result": record.get("final_status", record.get("status")),
                "reason": record.get("reason"),
                "filling_mode": record.get("filling_mode"),
                "mt5_retcode": record.get("mt5_retcode", record.get("retcode")),
                "mt5_comment": record.get("order_check_comment"),
                "diagnostic_code": record.get("diagnostic_code"),
                "diagnostics": record.get("diagnostics", {}),
                "execution_id": record.get("execution_id")
                or (record.get("diagnostics") or {}).get("execution_id"),
                "execution_mode": record.get("execution_mode"),
                "entry": record.get("entry_price"),
                "TP": record.get("target_price"),
                "SL": record.get("stop_price"),
                "reconciled_position": record.get("reconciled_position_count"),
                "execution_state": record.get("execution_state"),
                "actual_fill_price": record.get("actual_fill_price"),
                "slippage_points": record.get("slippage_points"),
                "actual_target_price": record.get("actual_target_price"),
                "actual_stop_price": record.get("actual_stop_price"),
                "actual_target_distance_points": record.get("actual_target_distance_points"),
                "actual_stop_distance_points": record.get("actual_stop_distance_points"),
                "unprotected_exposure_seconds": record.get("unprotected_exposure_seconds"),
            }
        )
    return rows


def _executed_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    """Project executed-trade metrics without treating labels as realized P&L."""
    trades = raw.get("closed_trades", raw.get("trades"))
    if not isinstance(trades, (int, float)) or trades < 0:
        return {
            "entries": None,
            "trades": None,
            "closed_trades": None,
            "open_positions": None,
            "wins": None,
            "losses": None,
            "breakeven": None,
            "points": None,
            "win_rate": None,
        }
    trades = int(trades)
    entries = raw.get("entries", 0)
    open_positions = raw.get("open_positions", 0)
    if trades == 0:
        wins = losses = breakeven = points = 0
    else:
        wins = raw.get("wins", raw.get("executed_wins"))
        losses = raw.get("losses", raw.get("executed_losses"))
        breakeven = raw.get("breakeven", 0)
        points = raw.get("points", raw.get("executed_points"))
    return {
        "entries": entries,
        "trades": trades,
        "closed_trades": trades,
        "open_positions": open_positions,
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "points": points,
        "win_rate": wins / trades if trades and isinstance(wins, (int, float)) else None,
    }


def _counterfactual_summary(labels: list[dict[str, Any]]) -> dict[str, Any]:
    points: list[float] = []
    for record in labels:
        outcome = record.get("outcome")
        if outcome not in {"TP", "SL"}:
            continue
        try:
            entry = float(record["entry_price"])
            target = float(record["target_price"])
            stop = float(record["stop_price"])
        except (KeyError, TypeError, ValueError):
            continue
        points.append(abs(target - entry) if outcome == "TP" else -abs(entry - stop))
    total = sum(points) if points else 0.0
    return {"points": total, "expectancy": total / len(points) if points else None}


def _event_records(records: list[dict[str, Any]]) -> tuple[MarketEvent, ...]:
    events = []
    for record in records:
        try:
            timestamp = datetime.fromisoformat(str(record["timestamp_utc"]))
            events.append(
                MarketEvent(
                    timestamp,
                    float(record["bid"]),
                    float(record["ask"]),
                    float(record["last"]),
                    float(record.get("volume", 0.0)),
                    frozenset(record.get("flags", ())),
                    record.get("source_sequence"),
                    record.get("symbol_context") or record.get("symbol"),
                    datetime.fromisoformat(record["session_open_utc"])
                    if record.get("session_open_utc")
                    else None,
                    datetime.fromisoformat(record["session_close_utc"])
                    if record.get("session_close_utc")
                    else None,
                    record.get("session_id_context") or record.get("session_id"),
                    record.get("session_source"),
                    record.get("session_provenance"),
                    frozenset(record.get("session_quality_flags", ())),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(events)


def market_intelligence_view_model(
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]] | None = None,
    labels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Adapt backend market intelligence to stable, UI-neutral display data."""
    session_ids = [
        record.get("session_id_context") or record.get("session_id") for record in records
    ]
    latest_session_id = next((value for value in reversed(session_ids) if value), None)
    if latest_session_id is not None:
        records = [
            record
            for record in records
            if (record.get("session_id_context") or record.get("session_id")) == latest_session_id
        ]
    events = tuple(
        sorted(
            _event_records(records),
            key=lambda event: (
                event.timestamp_utc,
                event.source_sequence is None,
                event.source_sequence or -1,
            ),
        )
    )
    states = build_market_states(events)
    if not states:
        return {
            "available": False,
            "summary": "MARKET_STATE_UNAVAILABLE",
            "reason": "No valid market events.",
            "state": None,
            "scales": [],
            "experience": {"status": "INSUFFICIENT_HISTORY", "summaries": []},
            "prediction": None,
        }
    state = states[-1]
    concepts = state.concepts
    display_concepts = dict(concepts)
    display_concepts["structure"] = (
        "TRENDING" if concepts.get("trend", "").startswith("TRENDING_") else "BALANCED"
    )
    current_direction = "BALANCED"
    if len(events) >= 2:
        current_direction = (
            "UP"
            if events[-1].last > events[-2].last
            else "DOWN"
            if events[-1].last < events[-2].last
            else "BALANCED"
        )
    summary_parts = [
        concepts.get("trend", "UNKNOWN"),
        concepts.get("range", "UNKNOWN"),
        "ABOVE_VWAP"
        if state.features.get("price_to_vwap", 0) > 0
        else "BELOW_VWAP"
        if state.features.get("price_to_vwap", 0) < 0
        else "AT_VWAP",
        "BUY_IMBALANCE"
        if state.features.get("tick_imbalance", 0) > 0.2
        else "SELL_IMBALANCE"
        if state.features.get("tick_imbalance", 0) < -0.2
        else "BALANCED_IMBALANCE",
    ]
    for name in ("breakout", "pullback", "failure"):
        if concepts.get(name) not in (None, "NONE"):
            summary_parts.append(concepts[name])
    latest_prediction = (predictions or [])[-1] if predictions else None
    memory = ExperienceMemory()
    state_by_timestamp = {item.timestamp_utc: item for item in states}
    for label in labels or []:
        try:
            timestamp = datetime.fromisoformat(str(label["timestamp_utc"])).astimezone(timezone.utc)
            linked = state_by_timestamp.get(timestamp)
            if linked is None:
                continue
            memory.observe(
                StateOutcomeObservation(
                    linked.state_id,
                    timestamp,
                    str(label.get("session_id") or linked.session_id or "unknown"),
                    str(label["side"]),
                    str(label["outcome"]),
                    float(label.get("gross_points", 0.0)),
                    label.get("model_id"),
                    label.get("confidence"),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    summaries = [summary for summary in memory.summaries() if summary.state_id == state.state_id]
    summary = summaries[0] if summaries else None
    sample_size = summary.occurrence_count if summary else 0
    scales = [
        {
            "timeframe": "tick/current",
            "direction": current_direction,
            "close": events[-1].last,
            "range": events[-1].ask - events[-1].bid,
            "partial": True,
            "complete": False,
        }
    ]
    for bar in state.scales:
        direction = "UP" if bar.close > bar.open else "DOWN" if bar.close < bar.open else "BALANCED"
        scales.append(
            {
                "timeframe": bar.timeframe,
                "direction": direction,
                "close": bar.close,
                "range": bar.high - bar.low,
                "partial": not bar.complete,
                "complete": bar.complete,
            }
        )
    scale_directions = {item["direction"] for item in scales}
    agreement = (
        "AGREE"
        if len(scale_directions) == 1
        else "DIVERGE"
        if len(scale_directions) > 1
        else "OBSERVING"
    )
    return {
        "available": True,
        "timestamp_utc": state.timestamp_utc.isoformat(),
        "summary": " · ".join(summary_parts),
        "reason": (
            f"{concepts.get('trend', 'UNKNOWN')} structure with "
            f"{concepts.get('range', 'UNKNOWN').lower()} range; "
            f"price is {summary_parts[2].lower().replace('_', ' ')} and scales {agreement.lower()}."
        ),
        "state": {
            "state_id": state.state_id,
            "concepts": display_concepts,
            "features": state.features,
            "quality_flags": sorted(state.quality_flags),
        },
        "scales": scales,
        "scale_alignment": agreement,
        "experience": {
            "status": "SUFFICIENT_HISTORY" if sample_size >= 5 else "INSUFFICIENT_HISTORY",
            "sample_size": sample_size,
            "occurrence_count": sum(item.state_id == state.state_id for item in states),
            "similar_context_count": sum(item.concepts == state.concepts for item in states),
            "summaries": [
                {
                    "occurrence_count": item.occurrence_count,
                    "long_tp_before_sl_rate": item.long_tp_before_sl_rate,
                    "short_tp_before_sl_rate": item.short_tp_before_sl_rate,
                    "expectancy": item.expectancy,
                    "recency_utc": item.recency_utc.isoformat() if item.recency_utc else None,
                    "confidence": item.confidence,
                    "outcome_distribution": item.outcome_distribution,
                }
                for item in summaries
            ],
        },
        "prediction": latest_prediction,
    }


def load_replay_snapshot(path: str | Path, *, limit: int = 100) -> dict[str, Any]:
    """Build a cockpit-compatible offline view from an immutable raw session."""
    events = tuple(recorded_events(path, limit=limit))
    records = [
        {
            "timestamp_utc": event.timestamp_utc.isoformat(),
            "bid": event.bid,
            "ask": event.ask,
            "last": event.last,
            "volume": event.volume,
            "flags": sorted(event.flags),
            "source_sequence": event.source_sequence,
            "symbol": event.symbol_context,
            "session_id_context": event.session_id,
        }
        for event in events
    ]
    return {
        "status": {
            "runtime_status": "OFFLINE",
            "symbol": events[-1].symbol_context if events else None,
        },
        "liveness": "OFFLINE",
        "heartbeat_age_seconds": None,
        "market": {},
        "operations": [],
        "streams": {
            "market_events": records,
            "predictions": [],
            "decisions": [],
            "executions": [],
            "executed_trades": [],
            "opportunities": [],
            "labels": [],
        },
        "lifecycle": [],
        "active_metadata": {},
        "session": {},
        "today": _executed_metrics({}),
        "learning": {},
        "experience": {
            "real_labels_recent": [],
            "finalized_recent": [],
            "pending_recent": [],
            "counts_recent": {outcome: 0 for outcome in ("TP", "SL", "AMBIGUOUS", "UNRESOLVED")},
            "side_counts_recent": {"LONG": 0, "SHORT": 0},
            "counterfactual": {"points": 0.0, "expectancy": None},
        },
        "diagnostics": {
            "replay": True,
            "path": str(path),
            "warnings": [],
            "errors": [],
            "status_path": None,
            "runtime_pid": None,
            "mt5_connected": None,
            "trade_allowed": None,
            "expert_advisors_allowed": None,
            "symbol_resolution_rationale": "offline replay",
            "recorder_state": None,
            "learning_worker_state": None,
            "model_path": None,
        },
        "market_intelligence": market_intelligence_view_model(records),
    }


def load_snapshot(config_path: str | Path = "sn1per.yaml", *, limit: int = 100) -> dict[str, Any]:
    """Load one small cockpit snapshot without initializing MT5 or runtime components."""
    config = load_config(config_path)
    status_path = StatusBridge(config.storage.status_file).path
    status = _read_json(status_path)
    for key in (
        "session",
        "today",
        "learning",
        "position",
        "trade_result",
        "opportunity_lifecycle",
        "since_model_activation",
    ):
        if key in status and not isinstance(status[key], dict):
            status.pop(key)
    for key in ("warnings", "errors"):
        if not isinstance(status.get(key, []), list):
            status[key] = []
    data_root = Path(config.storage.data_dir)
    experience_root = data_root / "experience"
    model_root = Path("models")
    streams = {
        name: _tail_jsonl(experience_root / f"{name}.jsonl", limit)
        for name in (
            "market_events",
            "predictions",
            "decisions",
            "executions",
            "executed_trades",
            "opportunities",
            "labels",
        )
    }
    lifecycle = _tail_jsonl(model_root / "lifecycle.jsonl", limit)
    market_events = streams["market_events"]
    if status.get("symbol"):
        market_events = [row for row in market_events if row.get("symbol") == status["symbol"]]
    streams["market_events"] = market_events
    if market_events:
        last = market_events[-1]
        market_events = [
            row
            for row in market_events
            if row.get("session_id") == last.get("session_id")
            and row.get("symbol") == last.get("symbol")
        ]
        streams["market_events"] = market_events
    market = _market_summary(market_events)
    operations = _operation_rows(
        streams["executions"], streams["decisions"], streams["predictions"]
    )
    active_model = status.get("active_model_id")
    active_path = model_root / f"sn1per_{active_model}" if active_model else None
    metadata = _read_json(active_path / "metadata.json") if active_path else {}
    session = status.get("session") if isinstance(status.get("session"), dict) else {}
    today_raw = status.get("today") if isinstance(status.get("today"), dict) else {}
    today = _executed_metrics(today_raw)
    learning = status.get("learning") if isinstance(status.get("learning"), dict) else {}
    learning = dict(learning)
    for event in reversed(lifecycle):
        evaluation = event.get("evaluation")
        if isinstance(evaluation, dict):
            for key in ("active_score", "candidate_score", "net_improvement", "reason"):
                if key not in learning and key in evaluation:
                    learning[key] = evaluation[key]
            break
    labels = streams["labels"]
    real_labels = [record for record in labels if record.get("origin") == "REAL"]
    finalized = [record for record in real_labels if record.get("outcome") != "UNRESOLVED"]
    counts = (
        {
            outcome: sum(record.get("outcome") == outcome for record in real_labels)
            for outcome in ("TP", "SL", "AMBIGUOUS", "UNRESOLVED")
        }
        if real_labels
        else {outcome: None for outcome in ("TP", "SL", "AMBIGUOUS", "UNRESOLVED")}
    )
    side_counts = (
        {
            side: sum(record.get("side") == side for record in real_labels)
            for side in ("LONG", "SHORT")
        }
        if real_labels
        else {"LONG": None, "SHORT": None}
    )
    return {
        "status": status,
        "liveness": liveness_state(status),
        "heartbeat_age_seconds": _age(status),
        "market": market,
        "market_intelligence": market_intelligence_view_model(
            streams["market_events"], streams["predictions"], streams["labels"]
        ),
        "operations": operations,
        "streams": streams,
        "lifecycle": lifecycle,
        "active_metadata": metadata,
        "session": session,
        "today": today,
        "learning": learning,
        "experience": {
            "real_labels_recent": real_labels,
            "finalized_recent": finalized,
            "pending_recent": [
                record for record in real_labels if record.get("outcome") == "UNRESOLVED"
            ],
            "counts_recent": counts,
            "side_counts_recent": side_counts,
            "counterfactual": _counterfactual_summary(finalized),
        },
        "diagnostics": {
            "status_path": str(status_path),
            "bridge_exists": status_path.is_file(),
            "runtime_pid": status.get("runtime_pid"),
            "mt5_connected": status.get("mt5_connected"),
            "trade_allowed": status.get("trade_allowed"),
            "expert_advisors_allowed": status.get("expert_advisors_allowed"),
            "recorder_state": status.get("recorder_state"),
            "model_path": str(active_path) if active_path else None,
            "learning_worker_state": learning.get("state"),
            "symbol_resolution_rationale": status.get("symbol_resolution_rationale"),
            "warnings": status.get("warnings", []),
            "errors": status.get("errors", [])
            or ([learning.get("error")] if learning.get("error") else []),
        },
    }
