from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from sn1per.adapters.mt5 import Mt5Tick
from sn1per.cli import app
from sn1per.domain import DecisionSide, LiveDecisionCycle, Prediction
from sn1per.experience import ExperienceStore
from sn1per.experience.store import scan_metrics_count, scan_metrics_since
from sn1per.features import FEATURE_NAMES
from sn1per.live import LiveInferenceError, observe_live
from sn1per.strategy import OpportunityLifecycle, Strategy

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _ticks(count: int = 55) -> list[Mt5Tick]:
    return [
        Mt5Tick(
            symbol="WING27",
            timestamp_utc=START + timedelta(seconds=index),
            bid=100 + index,
            ask=101 + index,
            last=100.5 + index,
            volume=10 + index,
        )
        for index in range(count)
    ]


class _Predictor:
    model_id = "live-fixture-001"
    feature_names = FEATURE_NAMES

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, snapshot):
        self.calls += 1
        return Prediction(snapshot.timestamp_utc, 0.8, 0.2, self.model_id, "features-v0")


class _NoOpportunityPredictor(_Predictor):
    def predict(self, snapshot):
        self.calls += 1
        return Prediction(snapshot.timestamp_utc, 0.5, 0.5, self.model_id, "features-v0")


class _StreamAdapter:
    def __init__(self, ticks: list[Mt5Tick]) -> None:
        self.ticks = ticks
        self.calls: list[str] = []

    def stream_ticks(self, symbol, **kwargs):
        self.calls.append(symbol)
        yield from self.ticks[: kwargs["max_ticks"]]


def test_live_observation_reuses_causal_features_and_handles_warmup() -> None:
    predictor = _Predictor()
    adapter = _StreamAdapter(_ticks())
    result = observe_live(
        adapter,
        "WING27",
        predictor,
        Strategy(0.6, 0.6),
        max_ticks=55,
        duration_seconds=10,
        poll_interval=0,
    )
    assert result.events_observed == 55
    assert result.ready_feature_snapshots == result.predictions == predictor.calls
    assert result.predictions > 0
    assert result.decision_counts == {"LONG": result.predictions, "SHORT": 0, "NONE": 0}
    assert result.model_id == "live-fixture-001"
    assert result.schema_compatible is True
    assert result.inference_latency_ms["count"] == result.predictions
    assert result.prediction_plus_explanation_latency_ms["count"] == result.predictions
    assert result.explanation_overhead_ms["count"] == result.predictions
    assert adapter.calls == ["WING27"]


def test_live_observation_emits_complete_cycle_after_execution() -> None:
    cycles: list[LiveDecisionCycle] = []

    def execute(_event, _prediction, _decision):
        return SimpleNamespace(
            status=SimpleNamespace(value="ACCEPTED"),
            submission_attempted=True,
            submission_retcode=10009,
            order_id=7,
            deal_id=8,
            reason="accepted",
        )

    result = observe_live(
        _StreamAdapter(_ticks(55)),
        "WING27",
        _Predictor(),
        Strategy(0.6, 0.6),
        max_ticks=55,
        duration_seconds=10,
        poll_interval=0,
        decision_handler=execute,
        cycle_handler=cycles.append,
    )

    assert result.predictions == len(cycles) > 0
    assert [cycle.cycle_sequence for cycle in cycles] == list(range(1, len(cycles) + 1))
    assert all(cycle.model_signal is DecisionSide.LONG for cycle in cycles)
    assert all(cycle.final_action == "ENTRY_LONG" for cycle in cycles)
    assert all(cycle.execution_status == "ACCEPTED" for cycle in cycles)
    assert all(cycle.order_id == 7 and cycle.deal_id == 8 for cycle in cycles)


def test_live_cycle_keeps_model_signal_when_position_blocks_action() -> None:
    cycles: list[LiveDecisionCycle] = []

    def execute(_event, _prediction, _decision):
        return SimpleNamespace(
            status=SimpleNamespace(value="ACCEPTED"),
            submission_attempted=True,
            submission_retcode=10009,
            reason="accepted",
        )

    observe_live(
        _StreamAdapter(_ticks(57)),
        "WING27",
        _Predictor(),
        Strategy(0.6, 0.6),
        max_ticks=57,
        duration_seconds=10,
        poll_interval=0,
        decision_handler=execute,
        lifecycle=OpportunityLifecycle(),
        cycle_handler=cycles.append,
    )

    assert len(cycles) > 1
    assert cycles[0].final_action == "ENTRY_LONG"
    assert cycles[1].model_signal is DecisionSide.LONG
    assert cycles[1].final_action == "BLOCKED_POSITION"


def test_live_cycle_exposes_utc_and_cooldown_parity_fields() -> None:
    cycles: list[LiveDecisionCycle] = []
    lifecycle_clock = [10.0]

    observe_live(
        _StreamAdapter(_ticks(55)),
        "WING27",
        _Predictor(),
        Strategy(0.6, 0.6),
        max_ticks=55,
        duration_seconds=10,
        poll_interval=0,
        lifecycle=OpportunityLifecycle(
            2.0, monotonic_clock=lambda: lifecycle_clock[0]
        ),
        cycle_handler=cycles.append,
    )

    assert cycles
    cycle = cycles[0]
    assert cycle.decision_timestamp_utc == cycle.prediction_timestamp_utc
    assert cycle.submission_timestamp_utc is None
    assert cycle.cooldown_duration_ms == 2000
    assert cycle.cooldown_remaining_ms == 0
    assert cycle.to_dict()["decision_timestamp_utc"] is not None


def test_live_cycle_keeps_none_when_lifecycle_reason_is_blocked() -> None:
    cycles: list[LiveDecisionCycle] = []

    class _OpenLifecycle(OpportunityLifecycle):
        def evaluate(self, timestamp, snapshot, prediction, decision, **kwargs):
            self.mark_open()
            return super().evaluate(timestamp, snapshot, prediction, decision, **kwargs)

    observe_live(
        _StreamAdapter(_ticks(55)),
        "WING27",
        _NoOpportunityPredictor(),
        Strategy(0.6, 0.6),
        max_ticks=55,
        duration_seconds=10,
        poll_interval=0,
        lifecycle=_OpenLifecycle(),
        cycle_handler=cycles.append,
    )

    assert cycles
    assert all(cycle.model_signal is DecisionSide.NONE for cycle in cycles)
    assert all(cycle.final_action == "NONE" for cycle in cycles)


def test_live_observation_persists_real_opportunities_and_maturation(tmp_path) -> None:
    store = ExperienceStore(tmp_path, session_id="live-fixture", origin="REAL")
    result = observe_live(
        _StreamAdapter(_ticks()),
        "WING27",
        _Predictor(),
        Strategy(0.6, 0.6),
        max_ticks=55,
        duration_seconds=10,
        poll_interval=0,
        experience_store=store,
        target_points=3,
        stop_points=2,
    )
    assert result.predictions > 0
    assert len(store.read_records("market_events")) == 55
    assert len(store.read_records("opportunities")) == result.predictions
    assert len(store.read_records("predictions")) == result.predictions
    assert store.read_records("labels")


def test_live_observation_intervals_do_not_rescan_market_history(tmp_path) -> None:
    store = ExperienceStore(
        tmp_path, session_id="live-incremental", origin="REAL", load_existing=False
    )
    start = scan_metrics_count()

    result = observe_live(
        _StreamAdapter(_ticks(250)),
        "WING27",
        _Predictor(),
        Strategy(0.6, 0.6),
        max_ticks=250,
        duration_seconds=10,
        poll_interval=0,
        experience_store=store,
        target_points=3,
        stop_points=2,
    )

    assert result.predictions > 0
    assert not {Path(metric["file"]).name for metric in scan_metrics_since(start)} & {
        "market_events.jsonl",
        "opportunities.jsonl",
    }


def test_live_observation_uses_new_predictor_after_refresh() -> None:
    first = _Predictor()
    first.model_id = "active-first"
    second = _Predictor()
    second.model_id = "active-second"
    calls = 0

    def refresh():
        nonlocal calls
        calls += 1
        return second if calls == 60 else None

    result = observe_live(
        _StreamAdapter(_ticks(75)),
        "WING27",
        first,
        Strategy(0.6, 0.6),
        max_ticks=75,
        duration_seconds=10,
        poll_interval=0,
        model_refresh=refresh,
    )
    assert {observation.model_id for observation in result.observations} == {
        "active-first",
        "active-second",
    }


def test_live_observation_rejects_incompatible_feature_schema() -> None:
    predictor = _Predictor()
    predictor.feature_names = ("not-a-feature",)
    try:
        observe_live(
            _StreamAdapter(_ticks(1)),
            "WING27",
            predictor,
            Strategy(),
            max_ticks=1,
            duration_seconds=1,
            poll_interval=0,
        )
    except LiveInferenceError as exc:
        assert "schema" in str(exc)
    else:
        raise AssertionError("incompatible schema was accepted")


class _CliAdapter(_StreamAdapter):
    def connect(self):
        return SimpleNamespace(
            connected=True,
            trade_allowed=True,
            expert_advisors_allowed=True,
        )

    def discover_instruments(self, root):
        return (
            SimpleNamespace(
                name="WING27",
                trade_allowed=True,
                tick_size=1.0,
                digits=2,
                volume_min=1.0,
                volume_max=10.0,
                volume_step=1.0,
                filling_mode=0,
            ),
        )

    def read_tick(self, symbol):
        return self.ticks[0]

    def close(self):
        pass


def test_live_observe_cli_is_bounded_and_read_only(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sn1per.yaml").write_text("{}", encoding="utf-8")
    adapter = _CliAdapter(_ticks())
    predictor = _Predictor()
    monkeypatch.setattr("sn1per.cli.Mt5Adapter", lambda: adapter)
    monkeypatch.setattr("sn1per.cli.load_model_bundle", lambda _: predictor)
    result = CliRunner().invoke(
        app,
        [
            "live-observe",
            "model-bundle",
            "--ticks",
            "55",
            "--seconds",
            "10",
            "--poll-interval",
            "0",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert '"model_id": "live-fixture-001"' in result.stdout
    assert '"events_observed": 55' in result.stdout
    assert adapter.calls == ["WING27"]


def test_live_observe_cli_resolves_active_when_model_is_omitted(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sn1per.yaml").write_text("{}", encoding="utf-8")
    adapter = _CliAdapter(_ticks())
    predictor = _Predictor()
    source = SimpleNamespace(
        predictor=predictor,
        path=tmp_path / "active-model",
        last_refresh_error=None,
        refresh=lambda: None,
    )
    monkeypatch.setattr("sn1per.cli.Mt5Adapter", lambda: adapter)
    monkeypatch.setattr("sn1per.cli.resolve_live_model", lambda *args, **kwargs: source)
    result = CliRunner().invoke(
        app,
        ["live-observe", "--ticks", "55", "--seconds", "10", "--poll-interval", "0"],
    )
    assert result.exit_code == 0, result.stdout
    assert '"model_id": "live-fixture-001"' in result.stdout


def test_live_trade_cli_resolves_active_without_forcing_an_order(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sn1per.yaml").write_text("{}", encoding="utf-8")
    adapter = _CliAdapter(_ticks())
    predictor = _NoOpportunityPredictor()
    source = SimpleNamespace(
        predictor=predictor,
        path=tmp_path / "active-model",
        last_refresh_error=None,
        refresh=lambda: None,
    )
    monkeypatch.setattr("sn1per.cli.Mt5Adapter", lambda: adapter)
    monkeypatch.setattr("sn1per.cli.resolve_live_model", lambda *args, **kwargs: source)
    result = CliRunner().invoke(
        app,
        ["live-trade", "--ticks", "55", "--seconds", "10", "--poll-interval", "0"],
    )
    assert result.exit_code == 0, result.stdout
    assert '"status": "NO_OPPORTUNITY"' in result.stdout


def test_replayed_cycles_preserve_execution_parity_and_monotonic_publication(tmp_path) -> None:
    from sn1per.telemetry import ModelLiveReadModel, diagnose_model_live_parity, read_model_live

    outcomes = ("ACCEPTED", "BLOCKED_POSITION", "REJECTED", "NO_OPPORTUNITY")
    runs = []
    for run in range(2):
        publisher = ModelLiveReadModel(tmp_path / f"telemetry-{run}.json")
        cycles = []

        def execute(event, prediction, decision):
            status = outcomes[len(cycles) % len(outcomes)]
            return SimpleNamespace(
                status=SimpleNamespace(value=status),
                submission_attempted=status in {"ACCEPTED", "REJECTED"},
                order_id=len(cycles) + 1 if status == "ACCEPTED" else None,
            )

        def publish(cycle):
            cycles.append(cycle)
            publisher.update_cycle(cycle)
            if len(cycles) > 1:
                publisher.update_cycle(cycles[-2])

        try:
            observe_live(
                _StreamAdapter(_ticks(65)),
                "WING27",
                _Predictor(),
                Strategy(0.6, 0.6),
                max_ticks=65,
                poll_interval=0,
                decision_handler=execute,
                cycle_handler=publish,
            )
            publisher.flush()
            telemetry = read_model_live(publisher.path)
            assert diagnose_model_live_parity(cycles, telemetry).passed
            assert telemetry.current_cycle == cycles[-1]
            assert {cycle.final_action for cycle in cycles} >= {
                "ENTRY_LONG",
                "BLOCKED_POSITION",
                "REJECTED",
            }
            runs.append([cycle.to_dict() for cycle in cycles])
        finally:
            publisher.close()
    assert runs[0] == runs[1]


def test_long_observation_retains_only_bounded_recent_diagnostics() -> None:
    result = observe_live(
        _StreamAdapter(_ticks(2100)),
        "WING27",
        _Predictor(),
        Strategy(0.6, 0.6),
        max_ticks=2100,
        poll_interval=0,
    )
    assert result.predictions > 2000
    assert len(result.observations) == 1000
    assert result.inference_latency_ms["count"] == 1000


def test_async_explanation_and_evidence_do_not_serialize_execution(tmp_path) -> None:
    from threading import Event

    from sn1per.live.background import BackgroundLane

    first_action, second_action, explaining = Event(), Event(), Event()
    cores, details = [], []
    store = ExperienceStore(tmp_path, session_id="async", origin="SYNTHETIC", load_existing=False)
    evidence = BackgroundLane("test-evidence", batch_context=store.durable_batch)
    explanation = BackgroundLane("test-explanation", coalesce=True)

    def blocked_evidence():
        assert first_action.wait(5)

    evidence.submit(blocked_evidence)

    class Predictor(_Predictor):
        def explain(self, snapshot, prediction):
            assert first_action.is_set()
            explaining.set()
            assert second_action.wait(5)
            assert prediction.model_id == self.model_id
            return None, None

    def execute(event, prediction, decision):
        if first_action.is_set():
            assert explaining.wait(5)
            second_action.set()
        first_action.set()
        evidence.submit(
            store.record_lifecycle,
            {
                "event": "EXECUTION_FIXTURE",
                "prediction_id": prediction.prediction_id,
            },
        )
        return SimpleNamespace(status=SimpleNamespace(value="ACCEPTED"))

    try:
        observe_live(
            _StreamAdapter(_ticks(55)),
            "WING27",
            Predictor(),
            Strategy(0.6, 0.6),
            max_ticks=55,
            poll_interval=0,
            decision_handler=execute,
            experience_store=store,
            evidence_lane=evidence,
            explanation_lane=explanation,
            cycle_handler=cores.append,
            enrichment_handler=lambda c, e: details.append((c, e)),
        )
    finally:
        second_action.set()
        first_action.set()
        explanation.close()
        evidence.close()
    assert len(cores) == 5 and all(core.explanation is None for core in cores)
    assert [row["prediction_id"] for row in store.read_records("lifecycle")] == [
        core.prediction_id for core in cores
    ]
    assert all(core.prediction_id == detail.prediction_id for core, detail in details)


def test_streaming_batches_match_offline_labels_after_multiple_boundaries(tmp_path) -> None:
    from sn1per.labels.labeler import OfflineLabeler
    from sn1per.market.recorder import tick_to_market_event

    store = ExperienceStore(tmp_path, session_id="labels", origin="SYNTHETIC", load_existing=False)
    ticks = _ticks(350)
    result = observe_live(
        _StreamAdapter(ticks),
        "WING27",
        _Predictor(),
        Strategy(0.6, 0.6),
        max_ticks=len(ticks),
        poll_interval=0,
        experience_store=store,
        target_points=3,
        stop_points=2,
    )
    events = [tick_to_market_event(tick, i) for i, tick in enumerate(ticks)]
    expected = OfflineLabeler(3, 2, session_id="labels").label(events, range(50, 350)).labels
    actual = {
        (row["source_sequence"], row["side"]): row["outcome"]
        for row in store.read_records("labels")
    }
    assert result.predictions == 300
    assert actual == {(row.source_sequence, row.side.value): row.outcome.value for row in expected}


def test_poll_wait_subtracts_processing_and_preserves_duplicate_filter(monkeypatch) -> None:
    import time

    import pytest

    from sn1per.adapters.mt5 import Mt5Adapter

    clock = [0.0]
    waits = []
    ticks = iter([_ticks(2)[0], _ticks(2)[0], _ticks(2)[1]])
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    class Adapter(Mt5Adapter):
        def read_tick(self, symbol):
            return next(ticks)

    class Stop:
        def is_set(self):
            return False

        def wait(self, delay):
            waits.append(delay)
            clock[0] += delay
            return False

    stream = Adapter().stream_ticks("WING27", stop_event=Stop(), poll_interval=0.1, max_ticks=2)
    assert next(stream) == _ticks(2)[0]
    clock[0] += 0.04
    assert next(stream) == _ticks(2)[1]
    assert waits == pytest.approx([0.06, 0.1])
    assert list(stream) == []
