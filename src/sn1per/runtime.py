"""Thin operational coordinator for the existing LIVE and learning components."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import Any, Callable
from uuid import uuid4

from .adapters.mt5 import Mt5Adapter, Mt5Error, select_instrument
from .adapters.session_context import FileSessionContextProvider
from .config import Config, load_config
from .domain import DecisionSide
from .execution import LiveExecution, LiveExecutionMode, LiveExecutionResult, LiveTradeAccounting
from .experience import ExperienceStore
from .experience.store import clear_read_cache, scan_metrics_count, scan_metrics_since
from .learning import LearningProcess, start_learning_if_due
from .live import LiveModelSource, observe_live, resolve_live_model
from .live.background import BackgroundFailure, BackgroundLane
from .ml import ModelRegistry
from .status import HEARTBEAT_INTERVAL_SECONDS, StatusBridge, StatusBridgeError, heartbeat_payload
from .strategy import OpportunityLifecycle, Strategy
from .telemetry import ModelLiveReadModel

_LOGGER = logging.getLogger("sn1per.runtime")


@dataclass(frozen=True, slots=True)
class RuntimeResult:
    symbol: str
    model_id: str
    model_path: Path
    reconciled_position_count: int
    events_observed: int
    ready_feature_snapshots: int
    eligible_opportunities: int
    predictor_invocations: int
    successful_predictions: int
    predictions: int
    matured_real_examples: int
    pending_real_examples: int
    readiness_blockers: dict[str, int]
    decision_counts: dict[str, int]
    persisted_opportunities: int
    persisted_executions: int
    learning_status: str
    learning_error: str | None
    lifecycle: dict[str, Any]
    execution_mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "model_id": self.model_id,
            "model_path": self.model_path.as_posix(),
            "reconciled_position_count": self.reconciled_position_count,
            "events_observed": self.events_observed,
            "ready_feature_snapshots": self.ready_feature_snapshots,
            "eligible_opportunities": self.eligible_opportunities,
            "predictor_invocations": self.predictor_invocations,
            "successful_predictions": self.successful_predictions,
            "predictions": self.predictions,
            "matured_real_examples": self.matured_real_examples,
            "pending_real_examples": self.pending_real_examples,
            "readiness_blockers": self.readiness_blockers,
            "decision_counts": self.decision_counts,
            "persisted_opportunities": self.persisted_opportunities,
            "persisted_executions": self.persisted_executions,
            "learning_status": self.learning_status,
            "learning_error": self.learning_error,
            "lifecycle": self.lifecycle,
            "execution_mode": self.execution_mode,
        }


def _select_symbol(adapter: Mt5Adapter, root: str) -> tuple[Any, Any]:
    selection = select_instrument(adapter, root)
    return selection.symbol, selection.tick


def _activation_since(lifecycle: dict[str, Any]) -> datetime | None:
    value = lifecycle.get("activation_timestamp")
    return datetime.fromisoformat(value) if value else None


def _model_maturity(path: Path) -> str | None:
    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = metadata.get("maturity")
    return str(value) if value is not None else None


def _prediction_provenance(prediction, cycle_id: str) -> dict[str, object]:
    if prediction.intelligence_version is None:
        return {"cycle_id": cycle_id}
    return {
        "intelligence_version": prediction.intelligence_version,
        "directional_model_id": prediction.directional_model_id,
        "confidence_model_id": prediction.confidence_model_id,
        "feature_schema": prediction.feature_schema_version,
        "prediction_id": prediction.prediction_id,
        "cycle_id": cycle_id,
    }


def _heartbeat_loop(status: StatusBridge, stop: Event) -> None:
    while not stop.wait(HEARTBEAT_INTERVAL_SECONDS):
        try:
            status.refresh_heartbeat()
        except StatusBridgeError as exc:
            _LOGGER.warning(
                "heartbeat refresh failed; will retry",
                extra={"event": "heartbeat_refresh_failed", "error": str(exc)},
            )


def _experience_today(
    root: Path,
    stores: tuple[ExperienceStore, ...] | None = None,
    since: datetime | None = None,
) -> dict[str, Any]:
    today = datetime.now(timezone.utc).date()
    opportunities = entries = closed_trades = wins = losses = breakeven = 0
    points = 0.0
    real_examples = pending_real_examples = 0
    restored_stores = tuple(stores if stores is not None else ExperienceStore.discover(root))
    if not restored_stores:
        return {
            "opportunities": 0,
            "entries": 0,
            "trades": 0,
            "closed_trades": 0,
            "wins": 0,
            "losses": 0,
            "breakeven": 0,
            "points": 0.0,
            "real_examples": 0,
            "pending_real_examples": 0,
            "real_examples_since_previous_activation": 0,
        }

    # Each stream is shared by all discovered sessions. Read it once and aggregate
    # by record rather than replaying the complete file once per session.
    records = {
        stream: restored_stores[0].read_records(stream)
        for stream in ("opportunities", "executions", "executed_trades", "labels")
    }
    for record in records["opportunities"]:
        if datetime.fromisoformat(record["timestamp_utc"]).date() == today:
            opportunities += 1
    for record in records["executions"]:
        if record.get("status") == "ACCEPTED" or record.get("submission_result") == "ACCEPTED":
            timestamp = record.get("accepted_submission_timestamp_utc") or record.get(
                "decision_timestamp_utc"
            )
            if timestamp and datetime.fromisoformat(timestamp).date() == today:
                entries += 1
    for record in records["executed_trades"]:
        try:
            if datetime.fromisoformat(record["closed_at"]).date() != today:
                continue
            realized = float(record["realized_points"])
        except (KeyError, TypeError, ValueError):
            continue
        closed_trades += 1
        points += realized
        if realized > 0:
            wins += 1
        elif realized < 0:
            losses += 1
        else:
            breakeven += 1
    latest_labels: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records["labels"]:
        if record.get("origin") == "REAL":
            latest_labels[
                (
                    str(record.get("session_id")),
                    str(record.get("timestamp_utc")),
                    str(record.get("side")),
                )
            ] = record
    cutoff = since.astimezone(timezone.utc) if since is not None else None
    real_examples_since_previous_activation = 0
    for record in latest_labels.values():
        if record.get("outcome") == "UNRESOLVED":
            pending_real_examples += 1
        else:
            real_examples += 1
            timestamp = datetime.fromisoformat(record["timestamp_utc"])
            if cutoff is None or timestamp > cutoff:
                real_examples_since_previous_activation += 1
    return {
        "opportunities": opportunities,
        "entries": max(entries, closed_trades),
        "trades": closed_trades,
        "closed_trades": closed_trades,
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "points": points,
        "real_examples": real_examples,
        "pending_real_examples": pending_real_examples,
        "real_examples_since_previous_activation": real_examples_since_previous_activation,
    }


def run_operational(
    config_path: str | Path = "sn1per.yaml",
    *,
    model: str | Path | None = None,
    model_root: str | Path = "models",
    max_ticks: int | None = None,
    duration_seconds: float | None = None,
    poll_interval: float = 0.1,
    stop_event: Event | None = None,
    status_path: str | Path | None = None,
    adapter_factory: Callable[[], Mt5Adapter] = Mt5Adapter,
    model_resolver: Callable[..., LiveModelSource] = resolve_live_model,
    learning_starter: Callable[..., LearningProcess | None] = start_learning_if_due,
) -> RuntimeResult:
    """Start, supervise, and shut down one local operational runtime."""
    startup_started = perf_counter()
    startup_timings: dict[str, float | None] = {
        "heartbeat_seconds": None,
        "mt5_connected_seconds": None,
        "first_event_seconds": None,
        "first_prediction_seconds": None,
    }
    settings: Config = load_config(config_path)
    settings.storage.data_dir.mkdir(parents=True, exist_ok=True)
    status = StatusBridge(status_path or settings.storage.status_file)
    status.acquire()
    heartbeat_stop = Event()
    heartbeat_thread: Thread | None = None
    try:
        status.write(
            heartbeat_payload(
                runtime_status="ONLINE",
                recorder_state="STARTING",
                mt5_connected=False,
            )
        )
        startup_timings["heartbeat_seconds"] = perf_counter() - startup_started
    except Exception:
        status.release()
        raise
    heartbeat_thread = Thread(
        target=lambda: _heartbeat_loop(status, heartbeat_stop),
        name="sn1per-heartbeat",
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        registry_root = Path(model_root)
        lifecycle_summary = ModelRegistry(registry_root).lifecycle_summary()
        stop_event = stop_event or Event()
        if adapter_factory is Mt5Adapter and settings.mt5.session_context_file is not None:
            adapter = Mt5Adapter(
                session_context_provider=FileSessionContextProvider(
                    settings.mt5.session_context_file
                )
            )
        else:
            adapter = adapter_factory()
    except Exception:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=3.0)
        try:
            status.mark_offline()
        finally:
            status.release()
        raise
    evidence_lane = explanation_lane = status_lane = None
    positions_snapshot: tuple = ()
    decision_frame = (None, None, None)
    last_status_submit = 0.0
    cached_maturity_path = None
    cached_maturity = None
    learner: LearningProcess | None = None
    learning_error: str | None = None
    current_prediction: Any = None
    current_decision: Any = None
    current_trade_result: Any = None
    event_count = 0
    ready_count = 0
    prediction_count = 0
    persisted_opportunities = 0
    persisted_executions = 0
    activity = {
        "opportunities": 0,
        "entries": 0,
        "trades": 0,
        "closed_trades": 0,
        "wins": 0,
        "losses": 0,
        "breakeven": 0,
        "points": 0.0,
        "real_examples": 0,
        "pending_real_examples": 0,
    }
    activity_lock = Lock()
    accounting_lock = Lock()
    restore_stop = Event()
    restore_thread: Thread | None = None
    restore_state = "LOADING"
    restore_duration_seconds: float | None = None
    restore_scans: tuple[dict[str, Any], ...] = ()
    learning_candidate_id: str | None = None
    learning_finalization: dict[str, Any] | None = None
    learning_monitor_stop = Event()
    learning_monitor_thread: Thread | None = None
    session_activity = {
        "observed_events": 0,
        "eligible_opportunities": 0,
        "ready_feature_snapshots": 0,
        "predictor_invocations": 0,
        "successful_predictions": 0,
        "decisions": {side.value: 0 for side in DecisionSide},
        "matured_real_examples": 0,
        "pending_real_examples": 0,
        "readiness_blockers": {},
    }
    source: LiveModelSource | None = None
    selected: Any | None = None
    environment_capabilities: Any | None = None
    active_execution_mode: LiveExecutionMode | None = None
    symbol_rationale: str | None = None
    accounting: LiveTradeAccounting | None = None
    opportunity_lifecycle: OpportunityLifecycle | None = None

    def reconcile_accounting(positions: tuple) -> None:
        if accounting is None or not hasattr(adapter, "read_deals"):
            return
        try:
            with accounting_lock:
                closed = accounting.reconcile(positions=positions)
        except BackgroundFailure:
            raise
        except Exception as exc:
            # Position state remains authoritative even when deal-history
            # reconciliation is temporarily unavailable.
            _LOGGER.warning("trade accounting reconciliation failed: %s", exc)
            closed = ()
        for trade in closed:
            if opportunity_lifecycle is not None:
                state = opportunity_lifecycle.on_close(
                    datetime.fromisoformat(trade.closed_at), monotonic_now=monotonic()
                )
                persist(
                    store.record_lifecycle,
                    {
                        "event": "THESIS_CLOSED",
                        "timestamp_utc": trade.closed_at,
                        "trade_id": trade.trade_id,
                        "position_id": trade.position_id,
                        "side": trade.side,
                        **state.to_dict(),
                    },
                )
            with activity_lock:
                activity["closed_trades"] += 1
                activity["trades"] = activity["closed_trades"]
                activity["points"] += trade.realized_points
                if trade.outcome == "WIN":
                    activity["wins"] += 1
                elif trade.outcome == "LOSS":
                    activity["losses"] += 1
                else:
                    activity["breakeven"] += 1

    def persist(method, *args, **kwargs) -> None:
        if evidence_lane is not None:
            evidence_lane.submit(method, *args, **kwargs)
        else:
            method(*args, **kwargs)

    def refresh_execution_state(reference_timestamp_utc: datetime | None = None) -> None:
        """MT5 reconciliation and lifecycle mutations remain on the trading thread."""
        nonlocal positions_snapshot
        try:
            positions = tuple(adapter.read_positions(magic=91001))
            reconcile_accounting(positions)
            if (
                not positions
                and opportunity_lifecycle is not None
                and opportunity_lifecycle.is_open
            ):
                # MT5 is authoritative. Clear a lifecycle restored from a
                # position that has already disappeared, then keep the normal
                # post-exit cooldown instead of blocking indefinitely.
                closed_at = (
                    reference_timestamp_utc.astimezone(timezone.utc)
                    if reference_timestamp_utc is not None
                    else datetime.now(timezone.utc)
                )
                closed_state = opportunity_lifecycle.on_close(closed_at, monotonic_now=monotonic())
                persist(
                    store.record_lifecycle,
                    {
                        "event": "THESIS_CLOSED_RECONCILED_FLAT",
                        "timestamp_utc": closed_at.isoformat(),
                        **closed_state.to_dict(),
                    },
                )
            positions_snapshot = positions
        except BackgroundFailure:
            raise
        except Exception:
            _LOGGER.warning("execution state refresh unavailable", exc_info=True)

    def publish(runtime_status: str = "ONLINE", recorder_state: str = "ACTIVE") -> None:
        nonlocal last_status_submit
        now = perf_counter()
        force = runtime_status != "ONLINE" or recorder_state != "ACTIVE"
        if not force and now - last_status_submit < 0.25:
            return
        last_status_submit = now
        if status_lane is None:
            build_status(runtime_status, recorder_state)
        else:
            status_lane.submit(build_status, runtime_status, recorder_state)

    def build_status(runtime_status: str, recorder_state: str) -> None:
        """Optional formatting, registry reads and atomic status I/O run off-thread."""
        nonlocal cached_maturity_path, cached_maturity
        try:
            positions = positions_snapshot
            position = positions[0] if positions else None
            frame_prediction, frame_decision, frame_trade = decision_frame
            if source is not None and source.path != cached_maturity_path:
                cached_maturity = _model_maturity(source.path)
                cached_maturity_path = source.path
            with activity_lock:
                activity_snapshot = dict(activity)
            activity_snapshot["open_positions"] = len(positions)
            activity_snapshot["win_rate"] = (
                activity_snapshot["wins"] / activity_snapshot["closed_trades"]
                if activity_snapshot["closed_trades"]
                else 0.0
            )
            if learning_finalization is not None:
                learning_state = str(learning_finalization["state"])
            elif restore_state == "LOADING":
                learning_state = "LOADING"
            elif learner is None:
                learning_state = "FAILED" if learning_error else "NOT_DUE"
            else:
                learning_state = "RUNNING" if learner.is_alive() else "FINALIZING"
            lifecycle_now = ModelRegistry(registry_root).lifecycle_summary()
            finalization = learning_finalization or {}
            payload = heartbeat_payload(
                runtime_status=runtime_status,
                symbol=selected.name if selected is not None else None,
                mt5_connected=True,
                execution_mode=(
                    active_execution_mode.value if active_execution_mode is not None else None
                ),
                trade_allowed=(
                    getattr(environment_capabilities, "trade_allowed", None)
                    if environment_capabilities is not None
                    else None
                ),
                expert_advisors_allowed=(
                    getattr(environment_capabilities, "expert_advisors_allowed", None)
                    if environment_capabilities is not None
                    else None
                ),
                terminal_build=(
                    getattr(environment_capabilities, "terminal_build", None)
                    if environment_capabilities is not None
                    else None
                ),
                symbol_resolution_rationale=symbol_rationale,
                active_model_id=source.predictor.model_id if source is not None else None,
                model_maturity=cached_maturity,
                p_long=frame_prediction.p_long if frame_prediction is not None else None,
                p_short=frame_prediction.p_short if frame_prediction is not None else None,
                current_decision=(
                    frame_decision.side.value if frame_decision is not None else None
                ),
                position={
                    "state": "OPEN" if position else "FLAT",
                    "side": getattr(position, "side", None),
                    "quantity": getattr(position, "volume", None),
                    "entry": getattr(position, "price_open", None),
                    "tp": getattr(position, "take_profit", None),
                    "sl": getattr(position, "stop_loss", None),
                },
                trade_result=frame_trade,
                opportunity_lifecycle=(
                    opportunity_lifecycle.state(
                        datetime.now(timezone.utc), monotonic_now=monotonic()
                    ).to_dict()
                    if opportunity_lifecycle is not None
                    else None
                ),
                today=activity_snapshot,
                session=dict(session_activity) | {"decisions": dict(session_activity["decisions"])},
                learning={
                    "state": learning_state,
                    "candidate_id": learning_candidate_id,
                    "worker_pid": (
                        getattr(getattr(learner, "process", None), "pid", None)
                        if learner is not None
                        else None
                    ),
                    "latest_candidate_id": lifecycle_now.get("latest_candidate_id"),
                    "evaluation_score": finalization.get("evaluation_score"),
                    "candidate_score": finalization.get("candidate_score"),
                    "active_score": finalization.get("active_score"),
                    "net_improvement": finalization.get("net_improvement"),
                    "active_model_before": finalization.get("active_model_before"),
                    "active_model_after": finalization.get("active_model_after"),
                    "decision": finalization.get("decision"),
                    "reason": finalization.get("reason"),
                    "completed_at": finalization.get("completed_at"),
                    "real_examples": activity_snapshot["real_examples"],
                    "pending_real_examples": activity_snapshot["pending_real_examples"],
                    "learning_trigger_eligible": restore_state != "LOADING"
                    and activity_snapshot["real_examples"]
                    >= settings.learning.minimum_real_experience,
                    "error": learning_error,
                    "finalization": learning_finalization,
                    "last_promotion_archive_result": (
                        finalization.get("last_promotion_archive_result")
                        if learning_finalization is not None
                        else None
                    ),
                },
                experience_restore={
                    "state": restore_state,
                    "duration_seconds": restore_duration_seconds,
                    "full_scans": len(restore_scans),
                    "scans": restore_scans,
                },
                startup_timings=startup_timings,
                last_promotion=lifecycle_now,
                recorder_state=recorder_state,
                events_observed=event_count,
                ready_feature_snapshots=ready_count,
                predictions=prediction_count,
                eligible_opportunities=session_activity["eligible_opportunities"],
                predictor_invocations=session_activity["predictor_invocations"],
                successful_predictions=session_activity["successful_predictions"],
                matured_real_examples=session_activity["matured_real_examples"],
                pending_real_examples=session_activity["pending_real_examples"],
            )
            status.write(payload)
        except Exception:
            return

    def finalize_learning() -> None:
        nonlocal learning_finalization, learning_error
        if learner is None or learning_finalization is not None:
            return
        completed_at = datetime.now(timezone.utc).isoformat()
        active_before: str | None = source.predictor.model_id if source is not None else None
        try:
            result = learner.result(timeout=1.0)
        except RuntimeError as exc:
            learning_error = str(exc)
            learning_finalization = {
                "state": "FAILED",
                "candidate_id": learning_candidate_id,
                "evaluation_score": None,
                "candidate_score": None,
                "active_score": None,
                "net_improvement": None,
                "active_model_before": active_before,
                "active_model_after": ModelRegistry(registry_root)
                .lifecycle_summary()
                .get("active_model_id"),
                "decision": None,
                "reason": str(exc),
                "completed_at": completed_at,
                "last_promotion_archive_result": None,
            }
            return

        promotion = result.report.get("promotion", {})
        action = str(promotion.get("action", "")).upper()
        decision = (
            "PROMOTED" if action == "PROMOTE" else "ARCHIVED" if action == "ARCHIVE" else None
        )
        if decision is None:
            learning_error = "learning result did not contain a terminal promotion decision"
            learning_finalization = {
                "state": "FAILED",
                "candidate_id": learning_candidate_id,
                "evaluation_score": promotion.get("candidate_score"),
                "candidate_score": promotion.get("candidate_score"),
                "active_score": promotion.get("active_score"),
                "net_improvement": promotion.get("net_improvement"),
                "active_model_before": active_before,
                "active_model_after": active_before,
                "decision": None,
                "reason": learning_error,
                "completed_at": completed_at,
                "last_promotion_archive_result": None,
            }
            return

        candidate_id = str(promotion.get("candidate_id", learning_candidate_id))
        active_before = promotion.get("predecessor_active_id") or active_before
        active_after = ModelRegistry(registry_root).lifecycle_summary().get("active_model_id")
        if active_after is None:
            active_after = active_before
        reason = str(promotion.get("reason", ""))
        completed_at = str(promotion.get("completed_at_utc", completed_at))
        lifecycle_event = "ACTIVATED" if decision == "PROMOTED" else "ARCHIVED"
        result_payload = {
            "event": lifecycle_event,
            "candidate_id": candidate_id,
            "evaluation_score": promotion.get("candidate_score"),
            "active_model_before": active_before,
            "active_model_after": active_after,
            "decision": decision,
            "reason": reason,
            "completed_at": completed_at,
        }
        learning_finalization = {
            "state": f"COMPLETED_{decision}",
            "candidate_id": candidate_id,
            "evaluation_score": promotion.get("candidate_score"),
            "candidate_score": promotion.get("candidate_score"),
            "active_score": promotion.get("active_score"),
            "net_improvement": promotion.get("net_improvement"),
            "active_model_before": active_before,
            "active_model_after": active_after,
            "decision": decision,
            "reason": reason,
            "completed_at": completed_at,
            "last_promotion_archive_result": result_payload,
        }

    def monitor_learning() -> None:
        while not learning_monitor_stop.wait(0.1):
            if learner is not None and not learner.is_alive():
                finalize_learning()
                publish()
                return

    try:
        connected = False
        for attempt in range(2):
            try:
                environment_capabilities = adapter.connect()
                connected = True
                startup_timings["mt5_connected_seconds"] = perf_counter() - startup_started
                break
            except Mt5Error:
                adapter.close()
                if attempt == 1:
                    raise
        if not connected:
            raise Mt5Error("MT5 connection could not be established")
        active_execution_mode = LiveExecutionMode(
            settings.execution.mode_for_account(getattr(adapter, "is_demo_account", None))
        )
        selection = select_instrument(adapter, settings.instrument.root)
        selected, symbol_rationale = selection.symbol, selection.rationale
        reconciled_positions = adapter.read_positions(magic=91001)
        positions_snapshot = tuple(reconciled_positions)
        source = model_resolver(
            model,
            model_root=model_root,
            account_is_demo=getattr(adapter, "is_demo_account", None),
        )
        opportunity_lifecycle = OpportunityLifecycle(
            settings.exploration.post_exit_cooldown_seconds,
            monotonic_clock=monotonic,
        )
        if reconciled_positions:
            existing_side = getattr(reconciled_positions[0], "side", None)
            try:
                existing_side = DecisionSide(existing_side)
            except (TypeError, ValueError):
                existing_side = None
            opportunity_lifecycle.mark_open(existing_side)
        publish(recorder_state="STARTING")
        store = ExperienceStore(
            settings.storage.data_dir,
            session_id=f"live-{uuid4().hex}",
            origin="REAL",
            load_existing=False,
        )
        evidence_lane = BackgroundLane("sn1per-evidence", batch_context=store.durable_batch)
        explanation_lane = BackgroundLane(
            "sn1per-explanations", coalesce=True, min_interval_seconds=0.1
        )
        status_lane = BackgroundLane("sn1per-status", coalesce=True)
        model_live = ModelLiveReadModel(settings.storage.data_dir / "model_live.json")
        accounting = LiveTradeAccounting(
            adapter,
            store,
            symbol=selected.name,
            magic=91001,
            record_trade=lambda trade: persist(store.record_executed_trade, trade),
        )
        execution = LiveExecution(
            adapter,
            selected.name,
            quantity=settings.execution.quantity,
            target_points=settings.strategy.target_points,
            stop_points=settings.strategy.stop_points,
            execution_mode=active_execution_mode,
        )
        refresh_execution_state()
        publish()

        def restore_history() -> None:
            nonlocal learner, learning_error, restore_state
            nonlocal restore_duration_seconds, restore_scans
            nonlocal learning_candidate_id, learning_monitor_thread
            started = perf_counter()
            scan_start = scan_metrics_count()
            try:
                stores = ExperienceStore.discover(settings.storage.data_dir, load_existing=False)
                restored = _experience_today(
                    settings.storage.data_dir,
                    stores,
                    since=_activation_since(lifecycle_summary),
                )
                real_examples_since_previous_activation = restored.pop(
                    "real_examples_since_previous_activation"
                )
                if restore_stop.is_set():
                    clear_read_cache()
                    return
                with activity_lock:
                    activity.update(restored)
                restore_scans = scan_metrics_since(scan_start)
                restore_duration_seconds = perf_counter() - started
                restore_state = "RESTORED"
                learning_candidate_id = f"runtime-{uuid4().hex}"
                try:
                    learner = learning_starter(
                        (),
                        experience_stores=stores,
                        since=_activation_since(lifecycle_summary),
                        baseline_model=source.path,
                        model_root=model_root,
                        report_root=settings.storage.data_dir / "runs",
                        candidate_id=learning_candidate_id,
                        config=settings,
                        real_examples_since_previous_activation=(
                            real_examples_since_previous_activation
                        ),
                    )
                except Exception as exc:
                    learning_error = f"learning startup failed: {exc}"
                if learner is not None:
                    learning_monitor_thread = Thread(
                        target=monitor_learning,
                        name="sn1per-learning-monitor",
                        daemon=True,
                    )
                    learning_monitor_thread.start()
                publish()
                clear_read_cache()
            except Exception as exc:
                restore_duration_seconds = perf_counter() - started
                restore_scans = scan_metrics_since(scan_start)
                restore_state = "FAILED"
                learning_error = f"experience restore failed: {exc}"
                publish()
                clear_read_cache()

        def handle_decision(_event, prediction, decision) -> LiveExecutionResult:
            nonlocal decision_frame
            nonlocal current_prediction, current_decision, current_trade_result, prediction_count
            nonlocal ready_count
            nonlocal persisted_opportunities, persisted_executions
            current_prediction = prediction
            startup_timings["first_prediction_seconds"] = (
                startup_timings["first_prediction_seconds"] or perf_counter() - startup_started
            )
            current_decision = decision
            with activity_lock:
                activity["opportunities"] += 1
            ready_count += 1
            prediction_count += 1
            session_activity["eligible_opportunities"] += 1
            session_activity["ready_feature_snapshots"] += 1
            session_activity["predictor_invocations"] += 1
            session_activity["successful_predictions"] += 1
            session_activity["decisions"][decision.side.value] += 1
            cycle_id = f"cycle-{model_live.last_cycle_sequence + prediction_count:012d}"
            result = execution.execute(prediction, decision, cycle_id=cycle_id)
            persist(
                store.record_execution,
                result,
                provenance=_prediction_provenance(prediction, cycle_id),
                lifecycle=(
                    opportunity_lifecycle.state(
                        prediction.timestamp_utc, monotonic_now=monotonic()
                    ).to_dict()
                    if opportunity_lifecycle is not None
                    else None
                ),
            )
            persisted_opportunities += 1
            persisted_executions += 1
            if result.submission_result == "ACCEPTED":
                with activity_lock:
                    activity["entries"] += 1
            current_trade_result = {
                "status": result.status.value,
                "reason": result.reason,
                "execution_mode": result.execution_mode.value,
                "model_id": result.model_id,
                "decision_timestamp_utc": prediction.timestamp_utc.isoformat(),
                "side": decision.side.value,
                "p_long": prediction.p_long,
                "p_short": prediction.p_short,
                "eligible": decision.side.value in {"LONG", "SHORT"},
                "reason_codes": list(decision.reason_codes),
                "execution_attempted": result.submission_attempted,
                "block_or_rejection_reason": result.reason,
                "position_count_before": result.position_count_before,
                "reconciled_position_count": result.reconciled_position_count,
                "quantity_requested": execution.quantity,
                "quantity": result.quantity or execution.quantity,
                "entry_price": result.entry_price,
                "target_price": result.target_price,
                "stop_price": result.stop_price,
                "filling_mode": result.filling_mode,
                "check_attempted": result.order_check_attempted,
                "order_check_retcode": result.order_check_retcode,
                "order_check_comment": result.order_check_comment,
                "order_check_result": result.order_check_result,
                "submission_attempted": result.submission_attempted,
                "submission_retcode": result.submission_retcode or result.retcode,
                "submission_comment": result.submission_comment,
                "submission_result": result.submission_result,
                "mt5_retcode": result.submission_retcode or result.retcode,
                "order_id": result.order_id,
                "deal_id": result.deal_id,
                "final_status": result.status.value,
                "accepted_submission_timestamp_utc": result.accepted_submission_timestamp_utc,
                "submission_timestamp_utc": result.submission_timestamp_utc,
                "pending_age_seconds": result.pending_age_seconds,
                "reconciliation_attempts": result.reconciliation_attempts,
                "last_reconciled_position_count": result.last_reconciled_position_count,
                "reconciliation_state": result.reconciliation_state,
                "guard_cleared_timestamp_utc": result.guard_cleared_timestamp_utc,
                "diagnostic_code": result.diagnostic_code,
                "diagnostics": result.diagnostics,
                "execution_id": result.execution_id,
                "execution_state": result.execution_state,
                "actual_fill_price": result.actual_fill_price,
                "slippage_points": result.slippage_points,
                "actual_target_price": result.actual_target_price,
                "actual_stop_price": result.actual_stop_price,
                "actual_target_distance_points": result.actual_target_distance_points,
                "actual_stop_distance_points": result.actual_stop_distance_points,
                "protection_attempts": result.protection_attempts,
                "unprotected_exposure_seconds": result.unprotected_exposure_seconds,
            }
            decision_frame = (prediction, decision, current_trade_result)
            if decision.side is not DecisionSide.NONE:
                refresh_execution_state(_event.timestamp_utc)
            publish()
            return result

        def handle_event(_event) -> None:
            nonlocal event_count, restore_thread
            refresh_execution_state(_event.timestamp_utc)
            event_count += 1
            startup_timings["first_event_seconds"] = (
                startup_timings["first_event_seconds"] or perf_counter() - startup_started
            )
            session_activity["observed_events"] = event_count
            if restore_thread is None:
                restore_thread = Thread(
                    target=restore_history,
                    name="sn1per-experience-restore",
                    daemon=True,
                )
                restore_thread.start()
            publish()

        try:
            live = observe_live(
                adapter,
                selected.name,
                source.predictor,
                Strategy.for_model(
                    settings.strategy,
                    settings.exploration,
                    model_maturity=_model_maturity(source.path),
                ),
                max_ticks=max_ticks,
                duration_seconds=duration_seconds,
                poll_interval=poll_interval,
                stop_event=stop_event,
                decision_handler=handle_decision,
                experience_store=store,
                target_points=settings.strategy.target_points,
                stop_points=settings.strategy.stop_points,
                model_refresh=source.refresh,
                event_handler=handle_event,
                lifecycle=opportunity_lifecycle,
                cycle_handler=model_live.update_cycle,
                cycle_sequence_start=model_live.last_cycle_sequence,
                evidence_lane=evidence_lane,
                explanation_lane=explanation_lane,
                enrichment_handler=model_live.enrich_cycle,
            )
        except Mt5Error:
            adapter.close()
            adapter.connect()
            selection = select_instrument(adapter, settings.instrument.root)
            selected, symbol_rationale = selection.symbol, selection.rationale
            live = observe_live(
                adapter,
                selected.name,
                source.predictor,
                Strategy.for_model(
                    settings.strategy,
                    settings.exploration,
                    model_maturity=_model_maturity(source.path),
                ),
                max_ticks=max_ticks,
                duration_seconds=duration_seconds,
                poll_interval=poll_interval,
                stop_event=stop_event,
                decision_handler=handle_decision,
                experience_store=store,
                target_points=settings.strategy.target_points,
                stop_points=settings.strategy.stop_points,
                model_refresh=source.refresh,
                event_handler=handle_event,
                lifecycle=opportunity_lifecycle,
                cycle_handler=model_live.update_cycle,
                cycle_sequence_start=model_live.last_cycle_sequence,
                evidence_lane=evidence_lane,
                explanation_lane=explanation_lane,
                enrichment_handler=model_live.enrich_cycle,
            )
    finally:
        stop_event.set()
        if restore_thread is not None:
            restore_thread.join(timeout=10.0)
        restore_stop.set()
        learning_monitor_stop.set()
        if learning_monitor_thread is not None:
            learning_monitor_thread.join(timeout=0.5)
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=HEARTBEAT_INTERVAL_SECONDS + 1.0)
        if learner is not None:
            learner.shutdown(timeout=0.25)
            if not learner.is_alive():
                finalize_learning()
        drain_error = None
        for lane in (explanation_lane, evidence_lane):
            if lane is not None:
                try:
                    lane.close()
                except BackgroundFailure as exc:
                    drain_error = exc
        try:
            if "store" in locals():
                if "live" in locals():
                    session_activity["observed_events"] = live.events_observed
                    session_activity["eligible_opportunities"] = live.eligible_opportunities
                    session_activity["ready_feature_snapshots"] = live.ready_feature_snapshots
                    session_activity["predictor_invocations"] = live.predictor_invocations
                    session_activity["successful_predictions"] = live.successful_predictions
                    session_activity["matured_real_examples"] = live.matured_real_examples
                    session_activity["pending_real_examples"] = live.pending_real_examples
                    session_activity["readiness_blockers"] = live.readiness_blockers
                publish(
                    runtime_status="OFFLINE",
                    recorder_state="PERSISTENCE_FAILED" if drain_error else "FLUSHED",
                )
                if status_lane is not None:
                    status_lane.close()
        finally:
            try:
                status.mark_offline()
            finally:
                status.release()
                adapter.close()
                if "model_live" in locals():
                    model_live.close()
        if drain_error is not None:
            raise drain_error

    if learning_finalization is not None:
        learning_status = str(learning_finalization["state"])
    elif learning_error:
        learning_status = "FAILED"
    elif learner is None:
        learning_status = "NOT_DUE"
    else:
        learning_status = "COMPLETED"
    return RuntimeResult(
        live.symbol,
        source.predictor.model_id,
        source.path,
        len(reconciled_positions),
        live.events_observed,
        live.ready_feature_snapshots,
        live.eligible_opportunities,
        live.predictor_invocations,
        live.successful_predictions,
        live.predictions,
        live.matured_real_examples,
        live.pending_real_examples,
        live.readiness_blockers,
        live.decision_counts,
        persisted_opportunities,
        persisted_executions,
        learning_status,
        learning_error or source.last_refresh_error,
        ModelRegistry(registry_root).lifecycle_summary(),
        execution_mode=active_execution_mode.value if active_execution_mode is not None else None,
    )


def format_runtime_result(result: RuntimeResult) -> str:
    return json.dumps(result.to_dict(), indent=2, sort_keys=True)
