"""Bounded read-only live inference using the replay-validated core path."""

from __future__ import annotations

import logging
import math
from collections import Counter, deque
from dataclasses import dataclass, replace
from datetime import datetime
from statistics import mean, median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Callable, Protocol

from ..adapters.mt5 import Mt5Adapter, Mt5Tick
from ..domain import (
    Decision,
    DecisionSide,
    ExplanationSnapshot,
    FeatureSnapshot,
    LiveDecisionCycle,
    MarketEvent,
    Prediction,
)
from ..features import FeatureEngine, SessionContext, TimeBaseline
from ..features.schema import feature_schema
from ..market.recorder import tick_to_market_event
from ..strategy import OpportunityLifecycle, Strategy
from .background import BackgroundLane

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..experience import ExperienceStore


class LiveInferenceError(RuntimeError):
    """Raised when live observation cannot safely run."""


class LivePredictor(Protocol):
    model_id: str
    feature_names: tuple[str, ...]

    def predict(self, snapshot: FeatureSnapshot) -> Prediction: ...


@dataclass(frozen=True, slots=True)
class LiveObservation:
    timestamp_utc: datetime
    model_id: str
    p_long: float
    p_short: float
    decision: DecisionSide
    confidence: float


@dataclass(frozen=True, slots=True)
class LiveObservationResult:
    model_id: str
    symbol: str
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
    first_event_timestamp_utc: datetime | None
    last_event_timestamp_utc: datetime | None
    inference_latency_ms: dict[str, float | int | None]
    prediction_plus_explanation_latency_ms: dict[str, float | int | None]
    explanation_overhead_ms: dict[str, float | int | None]
    schema_compatible: bool
    observations: tuple[LiveObservation, ...]


def _decision_cycle(
    sequence: int,
    event: MarketEvent,
    prediction: Prediction,
    explanation: ExplanationSnapshot | None,
    model_decision: Decision,
    final_decision: Decision,
    lifecycle_state: dict[str, object] | None,
    execution_result: Any,
) -> LiveDecisionCycle:
    block_reason = (
        next(
            (reason for reason in final_decision.reason_codes if reason.startswith("BLOCKED_")),
            None,
        )
        if model_decision.side is not DecisionSide.NONE
        else None
    )
    execution_status = getattr(getattr(execution_result, "status", None), "value", None)
    if execution_status == "BLOCKED_POSITION":
        block_reason = execution_status
    if block_reason is not None:
        final_action = block_reason
    elif execution_status == "ACCEPTED" and model_decision.side is not DecisionSide.NONE:
        final_action = f"ENTRY_{model_decision.side.value}"
    elif execution_status in {"REJECTED", "RECONCILIATION_FAILED", "NO_OPPORTUNITY"}:
        final_action = execution_status
    elif model_decision.side is DecisionSide.NONE:
        final_action = "NONE"
    elif final_decision.side is DecisionSide.NONE:
        final_action = "NO_OPPORTUNITY"
    else:
        final_action = final_decision.side.value
    accepted_at = getattr(execution_result, "accepted_submission_timestamp_utc", None)
    execution_timestamp = datetime.fromisoformat(accepted_at) if accepted_at else None
    submitted_at = getattr(execution_result, "submission_timestamp_utc", None)
    submission_timestamp = (
        datetime.fromisoformat(submitted_at) if submitted_at else execution_timestamp
    )
    lifecycle_values = lifecycle_state or {}
    raw_execution_mode = getattr(execution_result, "execution_mode", None)
    cooldown_started = lifecycle_values.get("cooldown_started_utc")
    cooldown_started_timestamp = (
        datetime.fromisoformat(str(cooldown_started)) if cooldown_started else None
    )
    return LiveDecisionCycle(
        cycle_sequence=sequence,
        cycle_id=f"cycle-{sequence:012d}",
        prediction_id=prediction.prediction_id or explanation.prediction_id,
        market_event_timestamp_utc=event.timestamp_utc,
        prediction_timestamp_utc=prediction.timestamp_utc,
        p_long=prediction.p_long,
        p_short=prediction.p_short,
        directional_edge=prediction.directional_edge,
        explanation=explanation,
        model_signal=model_decision.side,
        final_action=final_action,
        strategy_eligible=model_decision.side is not DecisionSide.NONE,
        threshold_evidence=model_decision.reason_codes,
        lifecycle_state=lifecycle_state,
        block_reason=block_reason,
        execution_attempted=bool(getattr(execution_result, "submission_attempted", False)),
        execution_status=execution_status,
        execution_reason=getattr(execution_result, "reason", None),
        execution_retcode=(
            getattr(execution_result, "submission_retcode", None)
            or getattr(execution_result, "retcode", None)
        ),
        order_id=getattr(execution_result, "order_id", None),
        deal_id=getattr(execution_result, "deal_id", None),
        execution_timestamp_utc=execution_timestamp,
        submission_timestamp_utc=submission_timestamp,
        model_id=prediction.model_id if explanation is None else None,
        feature_schema=prediction.feature_schema_version if explanation is None else None,
        model_maturity=prediction.model_maturity if explanation is None else None,
        decision_timestamp_utc=final_decision.timestamp_utc,
        cooldown_started_utc=cooldown_started_timestamp,
        cooldown_duration_ms=(
            float(lifecycle_values["cooldown_duration_ms"])
            if lifecycle_values.get("cooldown_duration_ms") is not None
            else None
        ),
        cooldown_remaining_ms=(
            float(lifecycle_values["cooldown_remaining_ms"])
            if lifecycle_values.get("cooldown_remaining_ms") is not None
            else None
        ),
        execution_state=getattr(execution_result, "execution_state", None),
        execution_id=getattr(execution_result, "execution_id", None),
        execution_mode=getattr(raw_execution_mode, "value", raw_execution_mode),
    )


def _latency_stats(latencies_ns: list[int] | deque[int]) -> dict[str, float | int | None]:
    if not latencies_ns:
        return {"count": 0, "min_ms": None, "mean_ms": None, "p50_ms": None, "max_ms": None}
    values = [latency / 1_000_000 for latency in latencies_ns]
    return {
        "count": len(values),
        "min_ms": min(values),
        "mean_ms": mean(values),
        "p50_ms": median(values),
        "max_ms": max(values),
    }


def observe_live(
    adapter: Mt5Adapter,
    symbol: str,
    predictor: LivePredictor,
    strategy: Strategy,
    *,
    max_ticks: int | None = 10,
    duration_seconds: float | None = 5.0,
    poll_interval: float = 0.1,
    stop_event: Any | None = None,
    decision_handler: Callable[[MarketEvent, Prediction, Decision], Any] | None = None,
    experience_store: "ExperienceStore | None" = None,
    target_points: float = 50,
    stop_points: float = 25,
    model_refresh: Callable[[], object | None] | None = None,
    event_handler: Callable[[MarketEvent], None] | None = None,
    maturation_interval: int = 100,
    lifecycle: OpportunityLifecycle | None = None,
    session_context: SessionContext | None = None,
    time_baseline: TimeBaseline | None = None,
    session_id: str | None = None,
    explanation_handler: Callable[[ExplanationSnapshot], None] | None = None,
    cycle_handler: Callable[[LiveDecisionCycle], None] | None = None,
    cycle_sequence_start: int = 0,
    evidence_lane: BackgroundLane | None = None,
    explanation_lane: BackgroundLane | None = None,
    enrichment_handler: Callable[[LiveDecisionCycle, ExplanationSnapshot], None] | None = None,
) -> LiveObservationResult:
    """Observe bounded MT5 ticks without placing, modifying, or closing orders."""
    if not symbol.strip():
        raise LiveInferenceError("selected symbol must not be empty")
    schema_version = getattr(predictor, "feature_schema_version", "features-v0")
    if tuple(predictor.feature_names) != feature_schema(schema_version).names:
        raise LiveInferenceError("model feature schema is incompatible with live features")
    if max_ticks is not None and max_ticks <= 0:
        raise LiveInferenceError("max ticks must be positive")
    if duration_seconds is not None and duration_seconds <= 0:
        raise LiveInferenceError("duration must be positive")
    if maturation_interval <= 0:
        raise LiveInferenceError("maturation interval must be positive")
    if stop_event is None:
        from threading import Event

        stop_event = Event()

    engine: FeatureEngine | None = None
    events: list[MarketEvent] = []
    streaming_maturation = experience_store is not None and not experience_store._load_existing
    observations: deque[LiveObservation] = deque(maxlen=1000)
    latencies: deque[int] = deque(maxlen=1000)
    combined_latencies: deque[int] = deque(maxlen=1000)
    explanation_overheads: deque[int] = deque(maxlen=1000)
    decision_counts = {side.value: 0 for side in DecisionSide}
    events_observed = 0
    ready_snapshots = 0
    predictor_invocations = 0
    readiness_blockers: Counter[str] = Counter()
    first_timestamp: datetime | None = None
    last_timestamp: datetime | None = None
    candidate_indices: list[int] = []
    cycle_sequence = cycle_sequence_start

    def persist(method: Callable, *args: Any, **kwargs: Any) -> None:
        if evidence_lane is not None:
            evidence_lane.submit(method, *args, **kwargs)
        else:
            method(*args, **kwargs)

    def persist_event(event: MarketEvent, snapshot: FeatureSnapshot) -> None:
        if experience_store is None:
            return
        persist(experience_store.record_market_event, event)
        persist(experience_store.record_feature_snapshot, snapshot)
        if streaming_maturation and len(events) >= maturation_interval:
            persist(
                experience_store.mature_batch,
                tuple(events),
                tuple(candidate_indices),
                target_points=target_points,
                stop_points=stop_points,
            )
            events.clear()
            candidate_indices.clear()

    def enrich(selected_predictor, snapshot, prediction, model_decision, core, inference_ns):
        started = perf_counter_ns()
        long_explanation = short_explanation = None
        intelligence_v2 = None
        explain = getattr(selected_predictor, "explain", None)
        if callable(explain):
            try:
                long_explanation, short_explanation = explain(snapshot, prediction)
            except Exception:
                _LOGGER.warning("optional explanation unavailable", exc_info=True)
        explain_v2 = getattr(selected_predictor, "explain_v2", None)
        if callable(explain_v2):
            try:
                intelligence_v2 = explain_v2(snapshot, prediction)
            except Exception:
                _LOGGER.warning("optional Intelligence V2 explanation unavailable", exc_info=True)
        explanation_ns = perf_counter_ns() - started
        combined_latencies.append(inference_ns + explanation_ns)
        explanation_overheads.append(explanation_ns)
        if not (experience_store or explanation_handler or cycle_handler):
            return
        detail = ExplanationSnapshot.from_prediction(
            snapshot,
            prediction,
            model_decision,
            long_explanation=long_explanation,
            short_explanation=short_explanation,
            intelligence_v2=intelligence_v2,
        )
        if experience_store is not None:
            persist(experience_store.record_explanation_snapshot, detail)
        if explanation_handler is not None:
            try:
                explanation_handler(detail)
            except Exception:
                _LOGGER.warning("optional explanation publication failed", exc_info=True)
        try:
            if enrichment_handler is not None:
                enrichment_handler(core, detail)
            elif cycle_handler is not None:
                cycle_handler(replace(core, explanation=detail))
        except Exception:
            _LOGGER.warning("optional cycle enrichment failed", exc_info=True)

    for tick in adapter.stream_ticks(
        symbol,
        stop_event=stop_event,
        poll_interval=poll_interval,
        max_ticks=max_ticks,
        duration_seconds=duration_seconds,
    ):
        if evidence_lane is not None:
            evidence_lane.check()
        if model_refresh is not None:
            refreshed = model_refresh()
            if refreshed is not None:
                predictor = refreshed
            schema_version = getattr(predictor, "feature_schema_version", "features-v0")
            if tuple(predictor.feature_names) != feature_schema(schema_version).names:
                raise LiveInferenceError("refreshed model feature schema is incompatible")
        if not isinstance(tick, Mt5Tick):
            raise LiveInferenceError("MT5 adapter yielded an invalid tick contract")
        event = tick_to_market_event(tick, events_observed)
        if engine is None:
            effective_context = session_context
            if effective_context is None and event.session_open_utc and event.session_close_utc:
                effective_context = SessionContext(
                    event.session_open_utc, event.session_close_utc, source="adapter"
                )
            engine = FeatureEngine(
                schema_version,
                session_context=effective_context,
                time_baseline=time_baseline,
                session_id=session_id or getattr(experience_store, "session_id", None),
            )
        if experience_store is not None:
            events.append(event)
        if event_handler is not None:
            event_handler(event)
        snapshot = engine.update(event)
        events_observed += 1
        first_timestamp = first_timestamp or event.timestamp_utc
        last_timestamp = event.timestamp_utc
        if not set(predictor.feature_names).issubset(snapshot.numeric_features):
            readiness_blockers.update(snapshot.quality_flags)
            persist_event(event, snapshot)
            continue
        ready_snapshots += 1
        predictor_invocations += 1
        started = perf_counter_ns()
        prediction = predictor.predict(snapshot)
        latencies.append(perf_counter_ns() - started)
        if (
            prediction.model_id != predictor.model_id
            or not math.isfinite(prediction.p_long)
            or not math.isfinite(prediction.p_short)
            or not 0 <= prediction.p_long <= 1
            or not 0 <= prediction.p_short <= 1
        ):
            raise LiveInferenceError("live predictor returned invalid probability telemetry")
        prediction = prediction.identified(snapshot)
        model_decision = strategy.decide(prediction)
        decision = model_decision
        lifecycle_state = None
        if lifecycle is not None:
            decision, lifecycle_snapshot = lifecycle.evaluate(
                event.timestamp_utc, snapshot, prediction, decision
            )
            lifecycle_state = lifecycle_snapshot.to_dict()
        decision_counts[decision.side.value] += 1
        observations.append(
            LiveObservation(
                timestamp_utc=prediction.timestamp_utc,
                model_id=prediction.model_id,
                p_long=prediction.p_long,
                p_short=prediction.p_short,
                decision=decision.side,
                confidence=decision.confidence,
            )
        )
        execution_result = None
        if decision_handler is not None:
            execution_result = decision_handler(event, prediction, decision)
            if (
                lifecycle is not None
                and decision.side is not DecisionSide.NONE
                and getattr(getattr(execution_result, "status", None), "value", None) == "ACCEPTED"
            ):
                opened = lifecycle.on_open(event.timestamp_utc, decision.side, snapshot)
                if experience_store is not None:
                    persist(
                        experience_store.record_lifecycle,
                        {
                            "event": "THESIS_OPENED",
                            "timestamp_utc": event.timestamp_utc.isoformat(),
                            "order_id": getattr(execution_result, "order_id", None),
                            "deal_id": getattr(execution_result, "deal_id", None),
                            **opened.to_dict(),
                        },
                    )
        cycle_sequence += 1
        core = _decision_cycle(
            cycle_sequence,
            event,
            prediction,
            None,
            model_decision,
            decision,
            lifecycle_state,
            execution_result,
        )
        if cycle_handler is not None and enrichment_handler is not None:
            try:
                cycle_handler(core)
            except Exception:
                _LOGGER.warning("optional core publication failed", exc_info=True)
        if experience_store is not None:
            provenance = _prediction_provenance(prediction, core.cycle_id)
            persist(experience_store.record_prediction, prediction, cycle_id=core.cycle_id)
            persist(
                experience_store.record_decision,
                decision,
                model_id=prediction.model_id,
                lifecycle=lifecycle_state,
                provenance=provenance,
            )
            persist(
                experience_store.record_opportunity,
                snapshot,
                prediction,
                decision,
                lifecycle=lifecycle_state,
                provenance=provenance,
            )
            candidate_indices.append(
                len(events) - 1 if streaming_maturation else events_observed - 1
            )
        persist_event(event, snapshot)
        if explanation_lane is not None:
            explanation_lane.submit(
                enrich, predictor, snapshot, prediction, model_decision, core, latencies[-1]
            )
        else:
            enrich(predictor, snapshot, prediction, model_decision, core, latencies[-1])
        if (
            experience_store is not None
            and not streaming_maturation
            and events_observed % maturation_interval == 0
            and candidate_indices
        ):
            persist(
                experience_store.mature,
                tuple(events),
                tuple(candidate_indices),
                target_points=target_points,
                stop_points=stop_points,
            )
    if streaming_maturation:
        persist(
            experience_store.mature_batch,
            tuple(events),
            tuple(candidate_indices),
            target_points=target_points,
            stop_points=stop_points,
            final=True,
        )
    elif experience_store is not None and candidate_indices:
        persist(
            experience_store.mature,
            tuple(events),
            tuple(candidate_indices),
            target_points=target_points,
            stop_points=stop_points,
        )
    if explanation_lane is not None:
        explanation_lane.flush()
    if evidence_lane is not None:
        evidence_lane.flush()
    if engine is not None:
        engine.finish_session()
    matured_real_examples = experience_store.finalized_real_count() if experience_store else 0
    pending_real_examples = experience_store.pending_real_count() if experience_store else 0
    return LiveObservationResult(
        model_id=predictor.model_id,
        symbol=symbol,
        events_observed=events_observed,
        ready_feature_snapshots=ready_snapshots,
        eligible_opportunities=ready_snapshots,
        predictor_invocations=predictor_invocations,
        successful_predictions=sum(decision_counts.values()),
        predictions=sum(decision_counts.values()),
        matured_real_examples=matured_real_examples,
        pending_real_examples=pending_real_examples,
        readiness_blockers=dict(sorted(readiness_blockers.items())),
        decision_counts=decision_counts,
        first_event_timestamp_utc=first_timestamp,
        last_event_timestamp_utc=last_timestamp,
        inference_latency_ms=_latency_stats(latencies),
        prediction_plus_explanation_latency_ms=_latency_stats(combined_latencies),
        explanation_overhead_ms=_latency_stats(explanation_overheads),
        schema_compatible=True,
        observations=tuple(observations),
    )


def _prediction_provenance(prediction: Prediction, cycle_id: str) -> dict[str, object]:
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
