"""MT5 live execution adapter for the explicit live-trade path."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import StrEnum
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from ..adapters.mt5 import Mt5Adapter, Mt5Error
from ..domain import Decision, DecisionSide, Prediction

logger = logging.getLogger(__name__)


class LiveExecutionStatus(StrEnum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    BLOCKED_POSITION = "BLOCKED_POSITION"
    NO_OPPORTUNITY = "NO_OPPORTUNITY"
    RECONCILIATION_FAILED = "RECONCILIATION_FAILED"


class LiveExecutionMode(StrEnum):
    PRE_ATTACH_STOPS = "PRE_ATTACH_STOPS"
    POST_FILL_STOPS = "POST_FILL_STOPS"


@dataclass(frozen=True, slots=True)
class LiveExecutionResult:
    status: LiveExecutionStatus
    model_id: str
    symbol: str
    side: DecisionSide
    reason: str
    execution_mode: LiveExecutionMode = LiveExecutionMode.PRE_ATTACH_STOPS
    quantity: float = 0.0
    entry_price: float | None = None
    target_price: float | None = None
    stop_price: float | None = None
    retcode: int | None = None
    order_id: int | None = None
    deal_id: int | None = None
    position_count_before: int = 0
    reconciled_position_count: int = 0
    filling_mode: int | None = None
    order_check_attempted: bool = False
    order_check_retcode: int | None = None
    order_check_comment: str | None = None
    order_check_result: str | None = None
    submission_retcode: int | None = None
    submission_comment: str | None = None
    submission_result: str | None = None
    submission_attempted: bool = False
    decision_timestamp_utc: str | None = None
    submission_timestamp_utc: str | None = None
    p_long: float | None = None
    p_short: float | None = None
    eligible: bool = False
    reason_codes: tuple[str, ...] = ()
    accepted_submission_timestamp_utc: str | None = None
    pending_age_seconds: float | None = None
    reconciliation_attempts: int = 0
    last_reconciled_position_count: int = 0
    reconciliation_state: str | None = None
    guard_cleared_timestamp_utc: str | None = None
    prediction_id: str | None = None
    execution_id: str | None = None
    diagnostic_code: str | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)
    execution_state: str | None = None
    actual_fill_price: float | None = None
    slippage_points: float | None = None
    actual_target_price: float | None = None
    actual_stop_price: float | None = None
    actual_target_distance_points: float | None = None
    actual_stop_distance_points: float | None = None
    protection_attempts: int = 0
    unprotected_exposure_seconds: float | None = None


@dataclass(slots=True)
class LiveExecution:
    """Submit at most one Sn1per position after MT5 position reconciliation."""

    adapter: Mt5Adapter
    symbol: str
    quantity: float = 1.0
    target_points: float = 50.0
    stop_points: float = 25.0
    magic: int = 91001
    comment: str = "sn1per"
    reconciliation_timeout_seconds: float = 5.0
    reconciliation_poll_seconds: float = 0.1
    max_tick_age_seconds: float | None = 5.0
    execution_mode: LiveExecutionMode = LiveExecutionMode.PRE_ATTACH_STOPS
    protection_retry_limit: int = 1

    def execute(
        self,
        prediction: Prediction,
        decision: Decision,
        *,
        cycle_id: str | None = None,
    ) -> LiveExecutionResult:
        execution_id = f"exec-{prediction.prediction_id or uuid4().hex}"
        result = self._execute(prediction, decision)
        diagnostics = dict(result.diagnostics)
        diagnostics.update(
            {
                "prediction_id": prediction.prediction_id,
                "decision_timestamp_utc": prediction.timestamp_utc.isoformat(),
                "execution_id": execution_id,
            }
        )
        if cycle_id is not None:
            diagnostics["cycle_id"] = cycle_id
        return replace(
            result,
            execution_mode=self.execution_mode,
            prediction_id=prediction.prediction_id,
            execution_id=execution_id,
            diagnostics=diagnostics,
        )

    def _execute(self, prediction: Prediction, decision: Decision) -> LiveExecutionResult:
        if decision.side is DecisionSide.NONE:
            return LiveExecutionResult(
                LiveExecutionStatus.NO_OPPORTUNITY,
                prediction.model_id,
                self.symbol,
                decision.side,
                "strategy returned NONE",
                quantity=self.quantity,
                position_count_before=0,
                decision_timestamp_utc=prediction.timestamp_utc.isoformat(),
                p_long=prediction.p_long,
                p_short=prediction.p_short,
                eligible=False,
                reason_codes=decision.reason_codes,
            )
        try:
            positions = self.adapter.read_positions(magic=self.magic)
        except Mt5Error as exc:
            return LiveExecutionResult(
                LiveExecutionStatus.REJECTED,
                prediction.model_id,
                self.symbol,
                decision.side,
                f"position reconciliation failed: {exc}",
                quantity=self.quantity,
                position_count_before=0,
                decision_timestamp_utc=prediction.timestamp_utc.isoformat(),
                p_long=prediction.p_long,
                p_short=prediction.p_short,
                eligible=True,
                reason_codes=decision.reason_codes,
            )
        if positions:
            return LiveExecutionResult(
                LiveExecutionStatus.BLOCKED_POSITION,
                prediction.model_id,
                self.symbol,
                decision.side,
                "an existing Sn1per position is open",
                quantity=self.quantity,
                position_count_before=len(positions),
                reconciled_position_count=len(positions),
                decision_timestamp_utc=prediction.timestamp_utc.isoformat(),
                p_long=prediction.p_long,
                p_short=prediction.p_short,
                eligible=True,
                reason_codes=decision.reason_codes,
            )
        if (
            self.execution_mode is LiveExecutionMode.POST_FILL_STOPS
            and self.adapter.is_demo_account is not True
        ):
            return LiveExecutionResult(
                LiveExecutionStatus.REJECTED,
                prediction.model_id,
                self.symbol,
                decision.side,
                "POST_FILL_STOPS is DEMO-only",
                quantity=self.quantity,
                eligible=True,
                reason_codes=decision.reason_codes,
                decision_timestamp_utc=prediction.timestamp_utc.isoformat(),
                diagnostic_code="POST_FILL_STOPS_DEMO_ONLY",
                execution_state="PROTECTION_FAILED",
            )
        entry_started = monotonic()
        result = self.adapter.execute_market_order(
            self.symbol,
            decision.side.value,
            self.quantity,
            target_points=self.target_points,
            stop_points=self.stop_points,
            magic=self.magic,
            comment=self.comment,
            max_tick_age_seconds=self.max_tick_age_seconds,
            now_utc=prediction.timestamp_utc,
            attach_stops=self.execution_mode is LiveExecutionMode.PRE_ATTACH_STOPS,
        )
        live_result = LiveExecutionResult(
            status=LiveExecutionStatus(result.status),
            model_id=prediction.model_id,
            symbol=self.symbol,
            side=decision.side,
            reason=result.reason,
            quantity=result.quantity or self.quantity,
            entry_price=result.entry_price,
            target_price=result.target_price,
            stop_price=result.stop_price,
            retcode=result.retcode,
            order_id=result.order_id,
            deal_id=result.deal_id,
            position_count_before=len(positions),
            filling_mode=result.filling_mode,
            order_check_attempted=result.order_check_attempted,
            order_check_retcode=result.order_check_retcode,
            order_check_comment=result.order_check_comment,
            order_check_result=result.order_check_result,
            submission_retcode=result.submission_retcode,
            submission_comment=result.submission_comment,
            submission_result=result.submission_result,
            submission_attempted=result.submission_attempted,
            diagnostic_code=result.diagnostic_code,
            diagnostics=dict(result.diagnostics),
            execution_state=(
                "ENTRY_SUBMITTED" if result.submission_attempted else None
            ),
            decision_timestamp_utc=prediction.timestamp_utc.isoformat(),
            p_long=prediction.p_long,
            p_short=prediction.p_short,
            eligible=True,
            reason_codes=decision.reason_codes,
        )
        live_diagnostics = dict(live_result.diagnostics)
        live_diagnostics["entry_order_latency_seconds"] = monotonic() - entry_started
        live_result = replace(live_result, diagnostics=live_diagnostics)
        if live_result.submission_attempted:
            diagnostics = dict(live_result.diagnostics)
            diagnostics["execution_state_history"] = ["ENTRY_SUBMITTED"]
            live_result = replace(live_result, diagnostics=diagnostics)
        submitted_at = (
            datetime.now(timezone.utc).isoformat() if live_result.submission_attempted else None
        )
        live_result = replace(live_result, submission_timestamp_utc=submitted_at)
        if not live_result.submission_attempted:
            return live_result
        if live_result.status is LiveExecutionStatus.ACCEPTED:
            accepted_at = (
                datetime.fromisoformat(submitted_at)
                if submitted_at
                else datetime.now(timezone.utc)
            )
            started = monotonic()
            attempts = 0
            last_count = 0
            while True:
                attempts += 1
                try:
                    reconciled = self.adapter.read_positions(magic=self.magic)
                except Mt5Error as exc:
                    cleared_at = datetime.now(timezone.utc)
                    logger.warning(
                        "post-submit position reconciliation failed",
                        extra={
                            "event": "RECONCILIATION_FAILED",
                            "reason": str(exc),
                            "attempts": attempts,
                        },
                    )
                    return replace(
                        live_result,
                        status=LiveExecutionStatus.RECONCILIATION_FAILED,
                        reason=f"post-submit position reconciliation failed: {exc}",
                        accepted_submission_timestamp_utc=accepted_at.isoformat(),
                        pending_age_seconds=monotonic() - started,
                        reconciliation_attempts=attempts,
                        reconciliation_state="FAILED",
                        guard_cleared_timestamp_utc=cleared_at.isoformat(),
                    )
                last_count = len(reconciled)
                age = monotonic() - started
                if reconciled:
                    confirmed_diagnostics = dict(live_result.diagnostics)
                    confirmed_diagnostics["fill_reconciliation_latency_seconds"] = age
                    confirmed = replace(
                        live_result,
                        execution_state=(
                            "ENTRY_FILLED_UNPROTECTED"
                            if self.execution_mode is LiveExecutionMode.POST_FILL_STOPS
                            else live_result.execution_state
                        ),
                        accepted_submission_timestamp_utc=accepted_at.isoformat(),
                        pending_age_seconds=age,
                        reconciliation_attempts=attempts,
                        last_reconciled_position_count=last_count,
                        reconciled_position_count=last_count,
                        reconciliation_state="CONFIRMED",
                        guard_cleared_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        diagnostics=confirmed_diagnostics,
                    )
                    if self.execution_mode is LiveExecutionMode.POST_FILL_STOPS:
                        confirmed_diagnostics = dict(confirmed.diagnostics)
                        confirmed_diagnostics["execution_state_history"] = [
                            "ENTRY_SUBMITTED",
                            "ENTRY_FILLED_UNPROTECTED",
                        ]
                        confirmed = replace(confirmed, diagnostics=confirmed_diagnostics)
                        filled_position = next(
                            (p for p in reconciled if p.symbol == self.symbol), reconciled[0]
                        )
                        return self._protect_filled_position(confirmed, filled_position)
                    return confirmed
                if age >= self.reconciliation_timeout_seconds:
                    cleared_at = datetime.now(timezone.utc)
                    logger.warning(
                        "post-submit position reconciliation timed out",
                        extra={
                            "event": "RECONCILIATION_FAILED",
                            "pending_age_seconds": age,
                            "attempts": attempts,
                            "position_count": last_count,
                        },
                    )
                    return replace(
                        live_result,
                        status=LiveExecutionStatus.RECONCILIATION_FAILED,
                        reason=(
                            "post-submit position reconciliation timed out "
                            f"after {age:.3f}s with {last_count} positions"
                        ),
                        accepted_submission_timestamp_utc=accepted_at.isoformat(),
                        pending_age_seconds=age,
                        reconciliation_attempts=attempts,
                        last_reconciled_position_count=last_count,
                        reconciliation_state="FAILED",
                        guard_cleared_timestamp_utc=cleared_at.isoformat(),
                    )
                sleep(
                    min(
                        self.reconciliation_poll_seconds,
                        self.reconciliation_timeout_seconds - age,
                    )
                )
        return live_result

    def _protect_filled_position(
        self,
        result: LiveExecutionResult,
        position: Any,
    ) -> LiveExecutionResult:
        fill_price = float(position.price_open)
        diagnostics = dict(result.diagnostics)
        diagnostics.update(
            {
                "actual_fill_price": fill_price,
                "fill_reconciliation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        exposure_started = monotonic()
        for attempt in range(self.protection_retry_limit + 1):
            # Re-read the authoritative position before every protection
            # attempt.  A retry must use the broker's current ticket, side,
            # volume, and fill rather than a stale local snapshot.
            try:
                current_position = next(
                    p
                    for p in self.adapter.read_positions(magic=self.magic)
                    if int(p.ticket) == int(position.ticket)
                )
            except (Mt5Error, StopIteration):
                current_position = None
            if current_position is None:
                diagnostics["execution_state_history"] = list(
                    diagnostics.get("execution_state_history", ())
                ) + ["PROTECTION_FAILED", "CLOSED_UNPROTECTED"]
                return replace(
                    result,
                    status=LiveExecutionStatus.REJECTED,
                    reason="filled position disappeared before protection",
                    execution_state="CLOSED_UNPROTECTED",
                    actual_fill_price=fill_price,
                    slippage_points=fill_price - float(result.entry_price or fill_price),
                    protection_attempts=attempt,
                    unprotected_exposure_seconds=monotonic() - exposure_started,
                    diagnostic_code="PROTECTION_FAILED",
                    diagnostics=diagnostics,
                )
            fill_price = float(current_position.price_open)
            history = list(diagnostics.get("execution_state_history", ()))
            if attempt:
                history.append("PROTECTION_RETRY")
            history.append("PROTECTION_SUBMITTED")
            diagnostics["execution_state_history"] = history
            diagnostics["fill_to_protection_request_latency_seconds"] = (
                monotonic() - exposure_started
            )
            protection_started = monotonic()
            protection = self.adapter.modify_position_stops(
                self.symbol,
                int(current_position.ticket),
                current_position.side,
                fill_price,
                target_points=self.target_points,
                stop_points=self.stop_points,
                magic=self.magic,
                comment=self.comment,
            )
            diagnostics["protection_request_latency_seconds"] = monotonic() - protection_started
            diagnostics.update(protection.diagnostics)
            try:
                verified = next(
                    p
                    for p in self.adapter.read_positions(magic=self.magic)
                    if int(p.ticket) == int(current_position.ticket)
                )
            except (Mt5Error, StopIteration):
                verified = None
            if (
                str(protection.status) == "ACCEPTED"
                and verified is not None
                and verified.stop_loss != 0
                and verified.take_profit != 0
            ):
                actual_target = float(verified.take_profit)
                actual_stop = float(verified.stop_loss)
                diagnostics["actual_target_price"] = actual_target
                diagnostics["actual_stop_price"] = actual_stop
                diagnostics["actual_target_distance_points"] = abs(actual_target - fill_price)
                diagnostics["actual_stop_distance_points"] = abs(fill_price - actual_stop)
                diagnostics["execution_state_history"] = history + ["PROTECTED"]
                return replace(
                    result,
                    execution_state="PROTECTED",
                    actual_fill_price=fill_price,
                    slippage_points=fill_price - float(result.entry_price or fill_price),
                    actual_target_price=actual_target,
                    actual_stop_price=actual_stop,
                    actual_target_distance_points=abs(actual_target - fill_price),
                    actual_stop_distance_points=abs(fill_price - actual_stop),
                    protection_attempts=attempt + 1,
                    unprotected_exposure_seconds=monotonic() - exposure_started,
                    diagnostics=diagnostics,
                )
        close = self.adapter.close_position(
            self.symbol,
            int(position.ticket),
            position.side,
            float(position.volume),
            magic=self.magic,
        )
        diagnostics.update(close.diagnostics)
        final_state = (
            "EMERGENCY_CLOSE"
            if str(close.status) == "ACCEPTED"
            else "PROTECTION_FAILED"
        )
        history = list(diagnostics.get("execution_state_history", ()))
        history.append("PROTECTION_FAILED")
        if final_state == "EMERGENCY_CLOSE":
            history.extend(["EMERGENCY_CLOSE", "CLOSED_UNPROTECTED"])
        diagnostics["execution_state_history"] = history
        return replace(
            result,
            status=LiveExecutionStatus.REJECTED,
            reason="protective stops failed; emergency close issued",
            execution_state=final_state,
            actual_fill_price=fill_price,
            slippage_points=fill_price - float(result.entry_price or fill_price),
            protection_attempts=self.protection_retry_limit + 1,
            unprotected_exposure_seconds=monotonic() - exposure_started,
            diagnostic_code="PROTECTION_FAILED",
            diagnostics=diagnostics,
        )
