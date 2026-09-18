from datetime import datetime, timezone
from types import SimpleNamespace

from typer.testing import CliRunner

from sn1per.adapters.mt5 import Mt5Adapter, is_order_check_success, is_order_send_success
from sn1per.cli import app
from sn1per.domain import Decision, DecisionSide, Prediction
from sn1per.execution import LiveExecution, LiveExecutionMode, LiveExecutionStatus
from sn1per.features import FEATURE_NAMES


class FakeTradingMt5:
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 10
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_CHECK = 0
    ORDER_TIME_GTC = 20
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    SYMBOL_FILLING_FOK = 1
    SYMBOL_FILLING_IOC = 2
    POSITION_TYPE_BUY = 0
    SYMBOL_TRADE_MODE_DISABLED = 0

    def __init__(
        self,
        *,
        trade_mode: int = 1,
        positions: list | None = None,
        appear_after_send: bool = True,
    ) -> None:
        self.trade_mode = trade_mode
        self.positions = positions or []
        self.appear_after_send = appear_after_send
        self.requests: list[dict] = []
        self.retcode = self.TRADE_RETCODE_DONE
        self.check_retcode = self.TRADE_RETCODE_CHECK
        self.checks: list[dict] = []

    def initialize(self):
        return True

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True, tradeapi_disabled=False)

    def account_info(self):
        return SimpleNamespace(trade_allowed=True, trade_expert=True)

    def symbols_get(self, *, group: str):
        return [
            SimpleNamespace(
                name="WING27",
                visible=True,
                trade_mode=self.trade_mode,
                trade_tick_size=0.25,
                digits=2,
                volume_min=1.0,
                volume_max=10.0,
                volume_step=0.5,
                filling_mode=2,
            )
        ]

    def symbol_select(self, symbol: str, enable: bool):
        return symbol == "WING27" and enable

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(
            time_msc=1767225600123,
            bid=100.0,
            ask=100.25,
            last=100.1,
            volume=1,
            flags=0,
        )

    def positions_get(self):
        return self.positions

    def order_send(self, request):
        self.requests.append(request)
        if self.appear_after_send and self.retcode in {
            self.TRADE_RETCODE_DONE,
            self.TRADE_RETCODE_DONE_PARTIAL,
        }:
            self.positions.append(
                SimpleNamespace(
                    symbol=request["symbol"], type=request["type"], volume=request["volume"],
                    price_open=request["price"], sl=request["sl"], tp=request["tp"],
                    time=1767225600, magic=request["magic"], comment=request["comment"],
                )
            )
        return SimpleNamespace(retcode=self.retcode, comment="done", order=11, deal=22)

    def order_check(self, request):
        self.checks.append(request)
        return SimpleNamespace(retcode=self.check_retcode, comment="check")

    def shutdown(self):
        pass

    def last_error(self):
        return (0, "ok")


class ConstrainedTradingMt5(FakeTradingMt5):
    def __init__(self, *, tick_size=5.0, stops_level=0, freeze_level=0, **kwargs):
        super().__init__(**kwargs)
        self.tick_size = tick_size
        self.stops_level = stops_level
        self.freeze_level = freeze_level
        self.tick_reads = 0
        self.move_before_send = False

    def symbols_get(self, *, group: str):
        return [
            SimpleNamespace(
                name="WING27",
                visible=True,
                trade_mode=self.trade_mode,
                trade_tick_size=self.tick_size,
                point=1.0,
                digits=0,
                volume_min=1.0,
                volume_max=10.0,
                volume_step=1.0,
                filling_mode=2,
                trade_stops_level=self.stops_level,
                trade_freeze_level=self.freeze_level,
            )
        ]

    def symbol_info_tick(self, symbol: str):
        self.tick_reads += 1
        offset = 1.0 if self.move_before_send and self.tick_reads > 1 else 0.0
        return SimpleNamespace(
            time_msc=1767225600123,
            bid=101.0 + offset,
            ask=104.0 + offset,
            last=102.0 + offset,
            volume=1,
            flags=0,
        )


class PostFillTradingMt5(FakeTradingMt5):
    ACCOUNT_TRADE_MODE_DEMO = 0
    TRADE_ACTION_SLTP = 6

    def account_info(self):
        return SimpleNamespace(trade_allowed=True, trade_expert=True, trade_mode=0)

    def order_send(self, request):
        self.requests.append(request)
        if request["action"] == self.TRADE_ACTION_SLTP:
            position = self.positions[0]
            position.sl = request["sl"]
            position.tp = request["tp"]
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE, comment="protected", order=0, deal=0
            )
        self.positions.append(
            SimpleNamespace(
                symbol=request["symbol"], type=request["type"], volume=request["volume"],
                price_open=request["price"] + 20, sl=0.0, tp=0.0,
                time=1767225600, magic=request["magic"], comment=request["comment"],
                ticket=77,
            )
        )
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, comment="filled", order=11, deal=22)


class CrossedQuoteTradingMt5(FakeTradingMt5):
    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(
            time_msc=1767225600123,
            bid=101.0,
            ask=99.0,
            last=100.0,
            volume=1,
            flags=0,
        )


class FailingProtectionTradingMt5(PostFillTradingMt5):
    def order_send(self, request):
        self.requests.append(request)
        if request["action"] == self.TRADE_ACTION_SLTP:
            return SimpleNamespace(retcode=10016, comment="Invalid stops", order=0, deal=0)
        if "position" in request:
            self.positions.clear()
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE, comment="closed", order=12, deal=23
            )
        self.positions.append(
            SimpleNamespace(
                symbol=request["symbol"], type=request["type"], volume=request["volume"],
                price_open=request["price"], sl=0.0, tp=0.0,
                time=1767225600, magic=request["magic"], comment=request["comment"], ticket=77,
            )
        )
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, comment="filled", order=11, deal=22)


def _prediction(side: DecisionSide) -> Prediction:
    return Prediction(
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        0.9 if side is DecisionSide.LONG else 0.1,
        0.9 if side is DecisionSide.SHORT else 0.1,
        "model-001",
        "features-v0",
    )


def _decision(side: DecisionSide) -> Decision:
    return Decision(_prediction(side).timestamp_utc, side, 0.9, ("threshold",))


def test_long_order_request_normalizes_quantity_and_attaches_barriers() -> None:
    api = FakeTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1.7)

    assert result.status == "ACCEPTED"
    request = api.requests[0]
    assert request["type"] == api.ORDER_TYPE_BUY
    assert request["volume"] == 1.5
    assert request["price"] == 100.25
    assert request["tp"] == 150.25
    assert request["sl"] == 75.25
    assert request["type_filling"] == api.ORDER_FILLING_IOC
    assert len(api.checks) == 1
    assert result.order_check_retcode == api.TRADE_RETCODE_CHECK
    assert result.order_check_comment == "check"
    assert result.order_check_result == "SUCCESS"
    assert result.submission_retcode == api.TRADE_RETCODE_DONE
    assert result.submission_comment == "done"
    assert result.submission_result == "ACCEPTED"
    assert result.submission_attempted is True
    assert api.checks[0] == api.requests[0]
    assert result.diagnostics["order_check_request"] == result.diagnostics["order_send_request"]


def test_order_check_zero_done_is_not_order_send_rejection() -> None:
    check = SimpleNamespace(retcode=0, comment="Done")
    send = SimpleNamespace(retcode=10009, comment="done")

    assert is_order_check_success(check)
    assert is_order_send_success(send)
    assert not is_order_send_success(check)


def test_short_order_request_uses_bid_entry_and_reversed_barriers() -> None:
    api = FakeTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "SHORT", 1)

    assert result.status == "ACCEPTED"
    request = api.requests[0]
    assert request["type"] == api.ORDER_TYPE_SELL
    assert request["price"] == 100.0
    assert request["tp"] == 50.0
    assert request["sl"] == 125.0


def test_tick_size_is_authoritative_for_buy_and_sell_stop_prices() -> None:
    api = ConstrainedTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()

    long_result = adapter.execute_market_order("WING27", "LONG", 1)
    api.positions.clear()
    short_result = adapter.execute_market_order("WING27", "SHORT", 1)

    assert long_result.status == "ACCEPTED"
    assert short_result.status == "ACCEPTED"
    assert api.requests[0]["price"] == 105.0
    assert api.requests[0]["tp"] == 155.0
    assert api.requests[0]["sl"] == 80.0
    assert api.requests[1]["price"] == 100.0
    assert api.requests[1]["tp"] == 50.0
    assert api.requests[1]["sl"] == 125.0
    for request in api.requests:
        assert all(value % 5 == 0 for value in (request["price"], request["tp"], request["sl"]))
    assert long_result.diagnostics["target_distance_ticks"] == 10
    assert long_result.diagnostics["stop_distance_ticks"] == 5


def test_minimum_stop_distance_blocks_before_order_send() -> None:
    api = ConstrainedTradingMt5(stops_level=26)
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1)

    assert result.status == "REJECTED"
    assert result.diagnostic_code == "INVALID_STOPS_MIN_DISTANCE"
    assert result.diagnostics["trade_stops_level"] == 26
    assert api.requests == []


def test_freeze_level_blocks_before_order_send() -> None:
    api = ConstrainedTradingMt5(freeze_level=26)
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "SHORT", 1)

    assert result.status == "REJECTED"
    assert result.diagnostic_code == "INVALID_STOPS_FREEZE_DISTANCE"
    assert api.requests == []


def test_stale_tick_blocks_when_explicit_age_limit_is_used() -> None:
    api = ConstrainedTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order(
        "WING27",
        "LONG",
        1,
        max_tick_age_seconds=1,
        now_utc=datetime(2026, 1, 1, 0, 0, 10, tzinfo=timezone.utc),
    )

    assert result.status == "REJECTED"
    assert result.diagnostic_code == "INVALID_STOPS_STALE_PRICE"
    assert api.requests == []


def test_post_fill_mode_uses_authoritative_fill_for_protection() -> None:
    api = PostFillTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()
    execution = LiveExecution(
        adapter,
        "WING27",
        execution_mode=LiveExecutionMode.POST_FILL_STOPS,
        reconciliation_timeout_seconds=1,
        reconciliation_poll_seconds=0,
    )

    result = execution.execute(
        _prediction(DecisionSide.LONG),
        _decision(DecisionSide.LONG),
        cycle_id="cycle-post-fill-1",
    )

    assert result.status is LiveExecutionStatus.ACCEPTED
    assert result.execution_mode is LiveExecutionMode.POST_FILL_STOPS
    assert result.execution_state == "PROTECTED"
    assert result.actual_fill_price == 120.25
    assert result.actual_target_price == 170.25
    assert result.actual_stop_price == 95.25
    assert result.protection_attempts == 1
    assert result.execution_id is not None
    assert result.diagnostics["execution_state_history"] == [
        "ENTRY_SUBMITTED",
        "ENTRY_FILLED_UNPROTECTED",
        "PROTECTION_SUBMITTED",
        "PROTECTED",
    ]
    assert "sl" not in api.requests[0] and "tp" not in api.requests[0]
    assert api.requests[1]["sl"] == 95.25 and api.requests[1]["tp"] == 170.25


def test_market_order_rejects_crossed_quote_before_submission() -> None:
    api = CrossedQuoteTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1)

    assert result.status == "REJECTED"
    assert result.diagnostic_code == "INVALID_QUOTE"
    assert result.diagnostics["quote_error"] == "market quote is crossed"
    assert api.requests == []


def test_post_fill_protection_failure_emergency_closes_after_bounded_retry() -> None:
    api = FailingProtectionTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()
    execution = LiveExecution(
        adapter,
        "WING27",
        execution_mode=LiveExecutionMode.POST_FILL_STOPS,
        reconciliation_timeout_seconds=1,
        reconciliation_poll_seconds=0,
        protection_retry_limit=1,
    )

    result = execution.execute(_prediction(DecisionSide.LONG), _decision(DecisionSide.LONG))

    assert result.status is LiveExecutionStatus.REJECTED
    assert result.execution_state == "EMERGENCY_CLOSE"
    assert result.protection_attempts == 2
    assert result.diagnostic_code == "PROTECTION_FAILED"
    assert result.diagnostics["execution_state_history"] == [
        "ENTRY_SUBMITTED",
        "ENTRY_FILLED_UNPROTECTED",
        "PROTECTION_SUBMITTED",
        "PROTECTION_RETRY",
        "PROTECTION_SUBMITTED",
        "PROTECTION_FAILED",
        "EMERGENCY_CLOSE",
        "CLOSED_UNPROTECTED",
    ]
    assert len(api.requests) == 4  # entry, two bounded protection attempts, emergency close
    assert api.positions == []


def test_quote_move_after_order_check_is_blocked_before_send() -> None:
    api = ConstrainedTradingMt5()
    api.move_before_send = True
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1)

    assert result.status == "REJECTED"
    assert result.diagnostic_code == "INVALID_STOPS_STALE_PRICE"
    assert result.diagnostics["stale_price_reason"] == "quote changed after order_check"
    assert api.requests == []


def test_rejected_order_is_normalized() -> None:
    api = FakeTradingMt5()
    api.retcode = 10006
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1)

    assert result.status == "REJECTED"
    assert result.retcode == 10006
    assert len(api.requests) == 1


def test_broker_invalid_stops_send_is_classified_as_slippage_risk() -> None:
    api = FakeTradingMt5()
    api.retcode = 10016
    api.order_send = lambda request: (
        api.requests.append(request)
        or SimpleNamespace(retcode=10016, comment="Invalid stops", order=0, deal=0)
    )
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1)

    assert result.diagnostic_code == "INVALID_STOPS_EXECUTION_SLIPPAGE_RISK"
    assert result.diagnostics["mt5_last_error"] == "0: ok"
    assert result.diagnostics["order_check_request"] == result.diagnostics["order_send_request"]


def test_order_check_rejection_is_explicit_and_does_not_submit() -> None:
    api = FakeTradingMt5()
    api.check_retcode = 10016
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1)

    assert result.status == "REJECTED"
    assert result.order_check_retcode == 10016
    assert result.order_check_comment == "check"
    assert result.submission_attempted is False
    assert result.diagnostic_code == "INVALID_STOPS_BROKER_CHECK"
    assert result.diagnostics["order_check_retcode"] == 10016
    assert "order check rejected" in result.reason
    assert api.requests == []


def test_invalid_capability_prevents_submission() -> None:
    api = FakeTradingMt5(trade_mode=0)
    adapter = Mt5Adapter(api)
    adapter.connect()

    result = adapter.execute_market_order("WING27", "LONG", 1)

    assert result.status == "REJECTED"
    assert "capability" in result.reason
    assert api.requests == []


def test_live_execution_reconciles_position_and_none_never_submits() -> None:
    position = SimpleNamespace(
        symbol="WING27",
        type=0,
        volume=1,
        price_open=100,
        sl=75,
        tp=150,
        time=1767225600,
        magic=91001,
        comment="sn1per",
    )
    api = FakeTradingMt5(positions=[position])
    adapter = Mt5Adapter(api)
    adapter.connect()
    execution = LiveExecution(adapter, "WING27")

    blocked = execution.execute(_prediction(DecisionSide.LONG), _decision(DecisionSide.LONG))
    none = execution.execute(
        _prediction(DecisionSide.NONE), _decision(DecisionSide.NONE)
    )

    assert blocked.status is LiveExecutionStatus.BLOCKED_POSITION
    assert blocked.reconciled_position_count == 1
    assert none.status is LiveExecutionStatus.NO_OPPORTUNITY
    assert api.requests == []


def test_live_execution_returns_accepted_result_without_local_position_state() -> None:
    api = FakeTradingMt5()
    adapter = Mt5Adapter(api)
    adapter.connect()
    execution = LiveExecution(adapter, "WING27", quantity=1)

    result = execution.execute(
        _prediction(DecisionSide.SHORT),
        _decision(DecisionSide.SHORT),
        cycle_id="cycle-000000000001",
    )

    assert result.status is LiveExecutionStatus.ACCEPTED
    assert result.side is DecisionSide.SHORT
    assert result.quantity == 1
    assert result.entry_price == 100
    second = execution.execute(_prediction(DecisionSide.SHORT), _decision(DecisionSide.SHORT))
    assert second.status is LiveExecutionStatus.BLOCKED_POSITION
    assert "existing Sn1per position" in second.reason
    assert result.reconciliation_state == "CONFIRMED"
    assert result.reconciliation_attempts == 1
    assert result.reconciled_position_count == 1
    assert result.diagnostics["cycle_id"] == "cycle-000000000001"
    assert len(api.requests) == 1


def test_pending_reconciliation_times_out_and_next_signal_can_submit() -> None:
    api = FakeTradingMt5(appear_after_send=False)
    adapter = Mt5Adapter(api)
    adapter.connect()
    execution = LiveExecution(
        adapter, "WING27", quantity=1, reconciliation_timeout_seconds=0
    )

    failed = execution.execute(_prediction(DecisionSide.SHORT), _decision(DecisionSide.SHORT))
    api.appear_after_send = True
    next_result = execution.execute(
        _prediction(DecisionSide.SHORT), _decision(DecisionSide.SHORT)
    )

    assert failed.status is LiveExecutionStatus.RECONCILIATION_FAILED
    assert failed.submission_result == "ACCEPTED"
    assert failed.reconciliation_state == "FAILED"
    assert failed.reconciliation_attempts == 1
    assert failed.last_reconciled_position_count == 0
    assert failed.guard_cleared_timestamp_utc is not None
    assert next_result.status is LiveExecutionStatus.ACCEPTED
    assert next_result.reconciliation_state == "CONFIRMED"
    assert len(api.requests) == 2


class _Predictor:
    model_id = "model-001"
    feature_names = FEATURE_NAMES

    def predict(self, snapshot):
        return Prediction(snapshot.timestamp_utc, 0.1, 0.1, self.model_id, "features-v0")


def test_live_trade_cli_reports_no_opportunity_without_order_submission(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sn1per.yaml").write_text("{}", encoding="utf-8")
    api = FakeTradingMt5()
    monkeypatch.setattr("sn1per.cli.Mt5Adapter", lambda: Mt5Adapter(api))
    monkeypatch.setattr("sn1per.cli.load_model_bundle", lambda _: _Predictor())

    result = CliRunner().invoke(
        app,
        ["live-trade", "model-bundle", "--ticks", "1", "--seconds", "1"],
    )

    assert result.exit_code == 0, result.stdout
    assert '"status": "NO_OPPORTUNITY"' in result.stdout
    assert api.requests == []
