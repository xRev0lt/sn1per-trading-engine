"""Initial Sn1per command-line interface."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from threading import Event
from time import time
from typing import Any
from uuid import uuid4

import typer

from . import __version__
from .adapters.mt5 import Mt5Adapter, Mt5Error, select_instrument
from .adapters.session_context import FileSessionContextProvider
from .config import ConfigError, load_config
from .context import PatternExperienceAggregator, build_context_graph
from .domain import DecisionSide
from .execution import (
    LiveExecution,
    LiveExecutionMode,
    LiveExecutionResult,
    LiveExecutionStatus,
    SimulatedExecution,
)
from .experience import ExperienceStore
from .features.offline import OfflineFeatureError, process_recorded_session
from .features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from .labels import LabelingError, process_recorded_session_labels
from .labels.contracts import LabelOutcome, LabelSide, OpportunityLabel
from .learning import LearningError, mature, start_learning_if_due
from .live import LiveInferenceError, LiveModelResolutionError, observe_live, resolve_live_model
from .live.background import BackgroundLane
from .logging import configure_logging
from .market.accumulation import accumulate_real, analyze_real_accumulation
from .market.coverage import analyze_coverage
from .market.historical import (
    acquire_historical_sessions,
    discover_historical_coverage,
)
from .market.profile import profile_recorded_sessions
from .market.recorder import RecordingError, TickRecorder, tick_to_market_event
from .market.scale import run_scale_study
from .market.session_context import (
    SessionContextManifestError,
    audit_session_context_coverage,
)
from .market.session_length import run_session_length_study
from .market.synthetic import (
    calibrate_session,
    generate_events,
    persist_synthetic_session,
    validate_generation,
)
from .market_learning import diagnose_real_history, diagnose_recorded_session
from .ml import (
    DATASET_SCHEMA_VERSION,
    DatasetError,
    InsufficientTrainingDataError,
    ModelRegistry,
    PredictorLoadError,
    build_datasets,
    load_model_bundle,
    split_temporal,
    train_baseline,
)
from .replay import ReplaySourceError, replay_session, replay_trading
from .runtime import format_runtime_result, run_operational
from .status import StatusBridge, liveness_state
from .strategy import OpportunityLifecycle, Strategy
from .telemetry import ModelLiveReadModel

app = typer.Typer(add_completion=False, no_args_is_help=True)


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


def version_callback(value: bool) -> None:
    if value:
        typer.echo(f"sn1per {__version__}")
        raise typer.Exit()


@app.callback()
def cli_callback(
    version: bool = typer.Option(False, "--version", callback=version_callback, is_eager=True),
) -> None:
    """Sn1per local-first trading engine."""
    del version
    configure_logging()


@app.command("config-check")
def config_check(path: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c")) -> None:
    """Validate a Sn1per YAML configuration."""
    try:
        config = load_config(path)
    except ConfigError as exc:
        typer.echo(f"configuration error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"valid configuration: {path} (instrument={config.instrument.root})")


@app.command("cockpit")
def cockpit(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    port: int = typer.Option(8501, "--port", min=1, max=65535),
) -> None:
    """Launch the local read-only Streamlit Operations Cockpit."""
    dashboard = Path(__file__).with_name("cockpit") / "app.py"
    environment = os.environ.copy()
    environment["SN1PER_COCKPIT_CONFIG"] = str(config)
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(dashboard), "--server.port", str(port)],
            env=environment,
            check=False,
        )
    except FileNotFoundError as exc:
        typer.echo(
            "cockpit requires the Streamlit dependency; install the project dependencies", err=True
        )
        raise typer.Exit(code=2) from exc
    raise typer.Exit(code=completed.returncode)


@app.command("status")
def status(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    model: Path | None = typer.Option(None, "--model"),
) -> None:
    """Report local configuration, model, and MT5 readiness without approval gates."""
    adapter = Mt5Adapter()
    report: dict[str, Any] = {"status": "DEGRADED"}
    try:
        settings = load_config(config)
        report["configuration"] = {
            "valid": True,
            "instrument_root": settings.instrument.root,
            "target_points": settings.strategy.target_points,
            "stop_points": settings.strategy.stop_points,
            "long_threshold": settings.strategy.long_threshold,
            "short_threshold": settings.strategy.short_threshold,
            "quantity": settings.execution.quantity,
            "demo_execution_mode": settings.execution.demo_mode,
            "real_execution_mode": settings.execution.real_mode,
        }
        if model is None:
            try:
                source = resolve_live_model(None, model_root=Path("models"))
                report["model"] = {
                    "provided": False,
                    "resolved_active": True,
                    "model_id": source.predictor.model_id,
                    "model_path": source.path.as_posix(),
                    "compatible": tuple(source.predictor.feature_names) == tuple(FEATURE_NAMES),
                }
            except LiveModelResolutionError as exc:
                report["model"] = {
                    "provided": False,
                    "resolved_active": False,
                    "compatible": None,
                    "error": str(exc),
                }
        else:
            loaded = load_model_bundle(model)
            report["model"] = {
                "provided": True,
                "model_id": loaded.model_id,
                "compatible": tuple(loaded.feature_names) == tuple(FEATURE_NAMES),
            }
        capabilities = adapter.connect()
        symbols = adapter.discover_instruments(settings.instrument.root)
        selection = select_instrument(adapter, settings.instrument.root, symbols)
        selected = selection.symbol
        report["mt5"] = {
            "connected": capabilities.connected,
            "environment_type": (
                "DEMO"
                if capabilities.demo_account is True
                else "REAL"
                if capabilities.demo_account is False
                else "UNKNOWN"
            ),
            "execution_mode": settings.execution.mode_for_account(capabilities.demo_account),
            "trade_allowed": capabilities.trade_allowed,
            "expert_advisors_allowed": capabilities.expert_advisors_allowed,
            "discovered_symbol_count": len(symbols),
            "selected_symbol": selected.name if selected else None,
            "selection_rationale": selection.rationale,
        }
        report["status"] = "READY" if capabilities.connected and selected else "DEGRADED"
    except (ConfigError, Mt5Error, PredictorLoadError, OSError, RuntimeError, ValueError) as exc:
        report["error"] = str(exc)
    finally:
        adapter.close()
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@app.command("status-bridge")
def status_bridge(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
) -> None:
    """Report the authoritative Python↔MT5 Common Files status bridge."""
    try:
        settings = load_config(config)
        bridge = StatusBridge(settings.storage.status_file)
        path = bridge.path.resolve()
        payload: dict[str, Any] | None = None
        if path.exists():
            try:
                decoded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(decoded, dict):
                    payload = decoded
            except (OSError, json.JSONDecodeError):
                payload = None
        modified = path.stat().st_mtime if path.exists() else None
        heartbeat_epoch = (
            payload.get("heartbeat_epoch")
            if payload and payload.get("heartbeat_epoch") is not None
            else payload.get("heartbeat_epoch_utc")
            if payload
            else None
        )
        heartbeat_age = None
        if heartbeat_epoch is not None:
            try:
                heartbeat_age = time() - float(heartbeat_epoch)
            except (TypeError, ValueError):
                heartbeat_age = None
        report = {
            "python_status_path": str(path),
            "ea_status_path": str(path),
            "ea_reader_contract": "FILE_COMMON / TERMINAL_COMMONDATA_PATH\\Files",
            "exists": path.exists(),
            "last_modified_epoch_utc": modified,
            "liveness": liveness_state(payload),
            "heartbeat_utc": payload.get("heartbeat_utc") if payload else None,
            "heartbeat_epoch": heartbeat_epoch,
            "heartbeat_age_seconds": heartbeat_age,
            "runtime_pid": payload.get("runtime_pid") if payload else None,
            "active_model_id": payload.get("active_model_id") if payload else None,
            "runtime_status": payload.get("runtime_status") if payload else None,
            "p_long": payload.get("p_long") if payload else None,
            "p_short": payload.get("p_short") if payload else None,
            "eligible_opportunities": payload.get("eligible_opportunities") if payload else None,
            "real_examples": (
                payload.get("learning", {}).get("real_examples")
                if payload and isinstance(payload.get("learning"), dict)
                else None
            ),
        }
    except (ConfigError, OSError, ValueError) as exc:
        typer.echo(json.dumps({"error": str(exc)}, indent=2, sort_keys=True))
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


def diagnostic_report(adapter: Mt5Adapter, root: str, bar_count: int) -> dict[str, Any]:
    """Read and return a diagnostic report containing no account identifiers."""
    capabilities = adapter.connect()
    try:
        symbols = adapter.discover_instruments(root)
        selection = select_instrument(adapter, root, symbols)
        selected, tick = selection.symbol, selection.tick
        bars = adapter.read_m1_bars(selected.name, bar_count)
        positions = adapter.read_positions()
        return {
            "capabilities": {
                "connected": capabilities.connected,
                "trade_allowed": capabilities.trade_allowed,
                "expert_advisors_allowed": capabilities.expert_advisors_allowed,
                "terminal_build": capabilities.terminal_build,
            },
            "instrument_root": root,
            "discovered_symbols": [
                {
                    "name": symbol.name,
                    "visible": symbol.visible,
                    "trade_allowed": symbol.trade_allowed,
                    "tick_size": symbol.tick_size,
                    "digits": symbol.digits,
                    "volume_min": symbol.volume_min,
                    "volume_max": symbol.volume_max,
                    "volume_step": symbol.volume_step,
                    "filling_mode": symbol.filling_mode,
                }
                for symbol in symbols
            ],
            "selected_symbol": {
                "name": selected.name,
                "reason": selection.rationale,
            },
            "tick": {
                "timestamp_utc": tick.timestamp_utc.isoformat(),
                "bid": tick.bid,
                "ask": tick.ask,
                "last": tick.last,
                "volume": tick.volume,
            },
            "m1_bars": {"requested": bar_count, "returned": len(bars)},
            "open_positions": len(positions),
        }
    finally:
        adapter.close()


def _select_symbol_with_tick(
    adapter: Mt5Adapter, root: str, symbols: tuple[Any, ...] | None = None
) -> tuple[Any, Any]:
    selection = select_instrument(adapter, root, symbols)
    return selection.symbol, selection.tick


@app.command("mt5-diagnostic")
def mt5_diagnostic(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    bars: int = typer.Option(100, "--bars", min=1, max=1000),
) -> None:
    """Read-only diagnostic of the connected MT5 environment."""
    try:
        settings = load_config(config)
        report = diagnostic_report(Mt5Adapter(), settings.instrument.root, bars)
    except (ConfigError, Mt5Error) as exc:
        typer.echo(f"MT5 diagnostic error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


@app.command("run")
def run(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    model: Path | None = typer.Option(None, "--model", help="Optional model override"),
    model_root: Path = typer.Option(Path("models"), "--model-root"),
    ticks: int | None = typer.Option(None, "--ticks", min=1),
    seconds: float | None = typer.Option(None, "--seconds", min=0.1),
    poll_interval: float = typer.Option(0.1, "--poll-interval", min=0.0),
) -> None:
    """Run the complete local Sn1per operational runtime."""
    try:
        result = run_operational(
            config,
            model=model,
            model_root=model_root,
            max_ticks=ticks,
            duration_seconds=seconds,
            poll_interval=poll_interval,
        )
    except (ConfigError, LiveModelResolutionError, Mt5Error, OSError, ValueError) as exc:
        typer.echo(f"runtime error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(format_runtime_result(result))


def _configured_mt5_adapter(settings: Any) -> Mt5Adapter:
    if settings.mt5.session_context_file is None:
        return Mt5Adapter()
    return Mt5Adapter(
        session_context_provider=FileSessionContextProvider(settings.mt5.session_context_file)
    )


@app.command("record-ticks")
def record_ticks(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    symbol: str | None = typer.Option(None, "--symbol"),
    ticks: int = typer.Option(10, "--ticks", min=1, max=100000),
    seconds: float = typer.Option(5.0, "--seconds", min=0.1, max=86400.0),
    poll_interval: float = typer.Option(0.1, "--poll-interval", min=0.0, max=10.0),
    data_dir: Path | None = typer.Option(None, "--data-dir"),
    session_id: str | None = typer.Option(None, "--session-id"),
) -> None:
    """Record a bounded, read-only sample of raw MT5 ticks to Parquet."""
    adapter = Mt5Adapter()
    events = []
    interrupted = False
    try:
        settings = load_config(config)
        adapter = _configured_mt5_adapter(settings)
        adapter.connect()
        symbols = adapter.discover_instruments(symbol or settings.instrument.root)
        selected, _ = _select_symbol_with_tick(adapter, symbol or settings.instrument.root, symbols)
        try:
            for sequence, tick in enumerate(
                adapter.stream_ticks(
                    selected.name,
                    stop_event=Event(),
                    poll_interval=poll_interval,
                    max_ticks=ticks,
                    duration_seconds=seconds,
                )
            ):
                events.append(tick_to_market_event(tick, sequence))
        except KeyboardInterrupt:
            interrupted = True
    except (ConfigError, Mt5Error, RecordingError) as exc:
        typer.echo(f"tick recording error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        adapter.close()

    try:
        metadata = TickRecorder(data_dir or settings.storage.data_dir).record(
            events,
            symbol=selected.name,
            session_id=session_id,
            interrupted=interrupted,
        )
    except RecordingError as exc:
        typer.echo(f"tick recording error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        json.dumps(
            {
                "session_id": metadata.session_id,
                "symbol": metadata.symbol,
                "path": metadata.path.as_posix(),
                "tick_count": metadata.tick_count,
                "first_timestamp_utc": metadata.first_timestamp_utc.isoformat(),
                "last_timestamp_utc": metadata.last_timestamp_utc.isoformat(),
                "interrupted": metadata.interrupted,
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("market-coverage")
def market_coverage(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    data_dir: Path | None = typer.Option(None, "--data-dir"),
) -> None:
    """Report recorded-session coverage and temporal training readiness."""
    try:
        settings = load_config(config)
        report = analyze_coverage(
            data_dir or settings.storage.data_dir,
            target_points=settings.strategy.target_points,
            stop_points=settings.strategy.stop_points,
        )
    except (ConfigError, OSError, ValueError) as exc:
        typer.echo(f"market coverage error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


@app.command("accumulate-real")
def accumulate_real_command(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    symbol: str | None = typer.Option(None, "--symbol"),
    ticks: int | None = typer.Option(None, "--ticks", min=1, max=10_000_000),
    seconds: float | None = typer.Option(None, "--seconds", min=0.1, max=31_536_000),
    poll_interval: float = typer.Option(0.1, "--poll-interval", min=0.0, max=10.0),
    data_dir: Path | None = typer.Option(None, "--data-dir"),
) -> None:
    """Accumulate forward-only REAL market events and contextual snapshots."""
    adapter = Mt5Adapter()
    try:
        settings = load_config(config)
        adapter = _configured_mt5_adapter(settings)
        adapter.connect()
        selected, _ = _select_symbol_with_tick(
            adapter,
            symbol or settings.instrument.root,
            adapter.discover_instruments(symbol or settings.instrument.root),
        )
        report = accumulate_real(
            adapter,
            symbol=selected.name,
            data_dir=data_dir or settings.storage.data_dir,
            max_ticks=ticks,
            duration_seconds=seconds,
            poll_interval=poll_interval,
        )
    except (ConfigError, Mt5Error, RecordingError, OSError, ValueError) as exc:
        typer.echo(f"real accumulation error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        adapter.close()
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


@app.command("accumulation-diagnostic")
def accumulation_diagnostic(
    data_dir: Path = typer.Option(Path("data"), "--data-dir"),
) -> None:
    """Report prospective REAL-session coverage and metadata drift."""
    typer.echo(
        json.dumps(
            analyze_real_accumulation(data_dir), ensure_ascii=False, indent=2, sort_keys=True
        )
    )


@app.command("market-profile")
def market_profile(
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    data_dir: Path | None = typer.Option(None, "--data-dir"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Generate a deterministic machine-readable profile from real sessions."""
    try:
        settings = load_config(config)
        profile = profile_recorded_sessions(
            data_dir or settings.storage.data_dir,
            target_points=settings.strategy.target_points,
            stop_points=settings.strategy.stop_points,
        )
        encoded = json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(encoded + "\n", encoding="utf-8")
    except (ConfigError, OSError, ValueError) as exc:
        typer.echo(f"market profile error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(encoded)


@app.command("session-context-coverage")
def session_context_coverage(
    manifest: Path = typer.Argument(..., help="Auditable historical session-context manifest"),
    stream: Path = typer.Option(
        Path("data/experience/market_events.jsonl"), "--stream", help="REAL event JSONL stream"
    ),
    exclude_date: list[str] = typer.Option(
        [], "--exclude-date", help="UTC date excluded from the experimental population"
    ),
) -> None:
    """Report authoritative session-context coverage without rewriting raw data."""
    try:
        report = audit_session_context_coverage(
            stream,
            manifest,
            excluded_dates=frozenset(exclude_date),
        )
    except (SessionContextManifestError, OSError, ValueError) as exc:
        typer.echo(f"session context coverage error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))


@app.command("synthetic-calibration")
def synthetic_calibration(
    real_session: Path = typer.Argument(..., help="Canonical real Parquet session"),
    tick_size: float | None = typer.Option(None, "--tick-size", min=0.00000001),
) -> None:
    """Inspect synthetic-generator calibration derived from one real session."""
    try:
        calibration = calibrate_session(real_session, tick_size=tick_size)
    except (OSError, ValueError) as exc:
        typer.echo(f"synthetic calibration error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(calibration.report(), ensure_ascii=False, indent=2, sort_keys=True))


@app.command("generate-synthetic")
def generate_synthetic(
    real_session: Path = typer.Argument(..., help="Canonical real Parquet calibration session"),
    ticks: int = typer.Option(1000, "--ticks", min=1, max=100000),
    seed: int = typer.Option(7, "--seed"),
    data_dir: Path = typer.Option(Path("data"), "--data-dir"),
    session_id: str | None = typer.Option(None, "--session-id"),
    tick_size: float | None = typer.Option(None, "--tick-size", min=0.00000001),
) -> None:
    """Generate one bounded synthetic session under a separate origin root."""
    try:
        calibration = calibrate_session(real_session, tick_size=tick_size)
        events = generate_events(calibration, tick_count=ticks, seed=seed)
        identifier = session_id or f"synthetic-{seed}-{ticks}"
        metadata = persist_synthetic_session(
            events, calibration, data_dir=data_dir, session_id=identifier, seed=seed
        )
    except (OSError, RecordingError, ValueError) as exc:
        typer.echo(f"synthetic generation error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        json.dumps(
            {
                "origin": "SYNTHETIC",
                "schema_version": "synthetic-session-v1",
                "session_id": metadata.session_id,
                "symbol": metadata.symbol,
                "path": metadata.path.as_posix(),
                "tick_count": metadata.tick_count,
                "seed": seed,
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("synthetic-coverage")
def synthetic_coverage(
    data_dir: Path = typer.Option(Path("data"), "--data-dir"),
) -> None:
    """Summarize generated sessions without including them in real coverage."""
    try:
        report = analyze_coverage(data_dir / "synthetic")
    except (OSError, ValueError) as exc:
        typer.echo(f"synthetic coverage error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    report["origin"] = "SYNTHETIC"
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


@app.command("synthetic-validate")
def synthetic_validate(
    real_session: Path = typer.Argument(..., help="Canonical real Parquet calibration session"),
    population: int = typer.Option(5, "--population", min=1, max=100),
    ticks: int = typer.Option(1000, "--ticks", min=10, max=100000),
    seed: int = typer.Option(7, "--seed"),
) -> None:
    """Compare a bounded synthetic validation population against real calibration data."""
    try:
        report = validate_generation(
            real_session, population=population, tick_count=ticks, seed=seed
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"synthetic validation error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


@app.command("synthetic-scale-study")
def synthetic_scale_study(
    real_session: Path = typer.Argument(..., help="Canonical real Parquet calibration session"),
    scales: str = typer.Option("25,100,500,1000,2000,5000", "--scales"),
    ticks: int | None = typer.Option(
        None,
        "--ticks",
        min=1,
        max=100000,
        help="Ticks per synthetic session; derive an operational length when omitted.",
    ),
    seed: int = typer.Option(17, "--seed"),
    max_runtime_seconds: float | None = typer.Option(
        None,
        "--max-runtime-seconds",
        min=0.001,
        help="Stop after this wall-clock budget and report unevaluated scales explicitly.",
    ),
    workers: int = typer.Option(
        1,
        "--workers",
        min=1,
        max=8,
        help="Independent per-session workers; ordered aggregation remains deterministic.",
    ),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Measure bounded synthetic scale, diversity, and saturation."""
    try:
        parsed_scales = tuple(int(value.strip()) for value in scales.split(",") if value.strip())
        report = run_scale_study(
            real_session,
            scales=parsed_scales,
            tick_count=ticks,
            seed=seed,
            max_runtime_seconds=max_runtime_seconds,
            workers=workers,
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"synthetic scale study error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    typer.echo(encoded)


@app.command("synthetic-session-length-study")
def synthetic_session_length_study(
    real_session: Path = typer.Argument(..., help="Canonical real Parquet calibration session"),
    lengths: str = typer.Option("4096,8192,16384,32768,50000", "--lengths"),
    population: int = typer.Option(5, "--population", min=1, max=25),
    seed: int = typer.Option(17, "--seed"),
    warmup_ticks: int = typer.Option(50, "--warmup-ticks", min=0),
    tail_guard_ticks: int = typer.Option(2048, "--tail-guard-ticks", min=0),
    label_stride: int = typer.Option(
        32,
        "--label-stride",
        min=1,
        help="Deterministic stride over fully warmed-up label candidates.",
    ),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Compare production fidelity across synthetic session lengths."""
    try:
        parsed_lengths = tuple(int(value.strip()) for value in lengths.split(",") if value.strip())
        report = run_session_length_study(
            real_session,
            lengths=parsed_lengths,
            population=population,
            seed=seed,
            warmup_ticks=warmup_ticks,
            tail_guard_ticks=tail_guard_ticks,
            label_stride=label_stride,
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"synthetic session length study error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    typer.echo(encoded)


def _historical_dates(from_date: str, to_date: str) -> tuple[date, date]:
    try:
        start = date.fromisoformat(from_date)
        end = date.fromisoformat(to_date)
    except ValueError as exc:
        raise ValueError("historical dates must use YYYY-MM-DD") from exc
    if end < start:
        raise ValueError("historical end date must not precede start date")
    return start, end


def _historical_contracts(adapter: Mt5Adapter, root: str, requested: list[str]) -> tuple[str, ...]:
    discovered = adapter.discover_instruments(root)
    available = {symbol.name for symbol in discovered}
    if requested:
        unknown = sorted(set(requested) - available)
        if unknown:
            raise Mt5Error(f"requested contracts were not dynamically discovered: {unknown}")
        return tuple(sorted(set(requested)))
    return tuple(sorted(available))


@app.command("historical-coverage")
def historical_coverage(
    from_date: str = typer.Option(..., "--from-date"),
    to_date: str = typer.Option(..., "--to-date"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    contract: list[str] = typer.Option([], "--contract"),
) -> None:
    """Discover real MT5 historical tick coverage by WIN contract and UTC date."""
    adapter = Mt5Adapter()
    try:
        settings = load_config(config)
        adapter = _configured_mt5_adapter(settings)
        start, end = _historical_dates(from_date, to_date)
        adapter.connect()
        contracts = _historical_contracts(adapter, settings.instrument.root, contract)
        reports = discover_historical_coverage(adapter, contracts, start, end)
        result = {
            "instrument_root": settings.instrument.root,
            "from_date_utc": start.isoformat(),
            "to_date_utc": end.isoformat(),
            "contracts": contracts,
            "coverage": [asdict(report) for report in reports],
        }
    except (ConfigError, Mt5Error, OSError, ValueError) as exc:
        typer.echo(f"historical coverage error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        adapter.close()
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _acquire_historical(
    *,
    config: Path,
    from_date: str,
    to_date: str,
    contract: list[str],
    data_dir: Path | None,
    max_ticks_per_session: int | None,
    all_contracts: bool,
) -> None:
    adapter = Mt5Adapter()
    try:
        settings = load_config(config)
        start, end = _historical_dates(from_date, to_date)
        adapter.connect()
        contracts = _historical_contracts(
            adapter, settings.instrument.root, [] if all_contracts else contract
        )
        results = acquire_historical_sessions(
            adapter,
            contracts,
            start,
            end,
            TickRecorder(data_dir or settings.storage.data_dir),
            max_ticks_per_session=max_ticks_per_session,
        )
        result = {
            "instrument_root": settings.instrument.root,
            "from_date_utc": start.isoformat(),
            "to_date_utc": end.isoformat(),
            "contracts": contracts,
            "sessions": [asdict(item) for item in results],
        }
    except (ConfigError, Mt5Error, OSError, RecordingError, ValueError) as exc:
        typer.echo(f"historical acquisition error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        adapter.close()
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))


@app.command("acquire-historical")
def acquire_historical(
    from_date: str = typer.Option(..., "--from-date"),
    to_date: str = typer.Option(..., "--to-date"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    contract: list[str] = typer.Option([], "--contract"),
    data_dir: Path | None = typer.Option(None, "--data-dir"),
    max_ticks_per_session: int | None = typer.Option(None, "--max-ticks-per-session", min=1),
) -> None:
    """Acquire bounded real MT5 history for selected dynamically discovered contracts."""
    _acquire_historical(
        config=config,
        from_date=from_date,
        to_date=to_date,
        contract=contract,
        data_dir=data_dir,
        max_ticks_per_session=max_ticks_per_session,
        all_contracts=False,
    )


@app.command("acquire-all-historical")
def acquire_all_historical(
    from_date: str = typer.Option(..., "--from-date"),
    to_date: str = typer.Option(..., "--to-date"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    data_dir: Path | None = typer.Option(None, "--data-dir"),
    max_ticks_per_session: int | None = typer.Option(None, "--max-ticks-per-session", min=1),
) -> None:
    """Acquire all available real history for currently discovered WIN contracts."""
    _acquire_historical(
        config=config,
        from_date=from_date,
        to_date=to_date,
        contract=[],
        data_dir=data_dir,
        max_ticks_per_session=max_ticks_per_session,
        all_contracts=True,
    )


@app.command("features-diagnostic")
def features_diagnostic(
    session: Path = typer.Argument(..., help="Recorded T2 Parquet session"),
    limit: int | None = typer.Option(None, "--limit", min=1),
) -> None:
    """Process a recorded tick session through the incremental Feature Engine."""
    try:
        result = process_recorded_session(session, limit)
    except (OfflineFeatureError, OSError, ValueError) as exc:
        typer.echo(f"feature diagnostic error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    first = result.snapshots[0]
    last = result.snapshots[-1]
    typer.echo(
        json.dumps(
            {
                "path": result.path.as_posix(),
                "snapshot_count": len(result.snapshots),
                "first_timestamp_utc": result.first_timestamp_utc.isoformat(),
                "last_timestamp_utc": result.last_timestamp_utc.isoformat(),
                "feature_counts": result.feature_counts,
                "first_snapshot": first.numeric_features,
                "last_snapshot": last.numeric_features,
                "last_quality_flags": sorted(last.quality_flags),
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("replay")
def replay(
    session: Path = typer.Argument(..., help="Recorded T2 Parquet session"),
    speed: str = typer.Option(
        "MAX", "--speed", help="1x, a positive multiplier such as 10x, or MAX"
    ),
    limit: int | None = typer.Option(None, "--limit", min=1),
) -> None:
    """Replay one recorded session through the shared Feature Engine."""
    try:
        result = replay_session(session, speed=speed, limit=limit)
    except (ReplaySourceError, OSError, ValueError) as exc:
        typer.echo(f"replay error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    feature_names = {name for snapshot in result.snapshots for name in snapshot.numeric_features}
    feature_counts = {
        name: sum(name in snapshot.numeric_features for snapshot in result.snapshots)
        for name in sorted(feature_names)
    }
    typer.echo(
        json.dumps(
            {
                "path": result.path.as_posix(),
                "speed": result.speed,
                "event_count": result.event_count,
                "snapshot_count": result.snapshot_count,
                "first_timestamp_utc": result.first_timestamp_utc.isoformat(),
                "last_timestamp_utc": result.last_timestamp_utc.isoformat(),
                "feature_counts": feature_counts,
                "last_snapshot": result.snapshots[-1].numeric_features,
                "last_quality_flags": sorted(result.snapshots[-1].quality_flags),
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("labels-diagnostic")
def labels_diagnostic(
    session: Path = typer.Argument(..., help="Recorded T2 Parquet session"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    target_points: float | None = typer.Option(None, "--target-points", min=0.000001),
    stop_points: float | None = typer.Option(None, "--stop-points", min=0.000001),
    limit: int | None = typer.Option(None, "--limit", min=1),
) -> None:
    """Run causal offline labels after Feature Engine warm-up."""
    try:
        settings = load_config(config)
        result = process_recorded_session_labels(
            session,
            target_points=target_points or settings.strategy.target_points,
            stop_points=stop_points or settings.strategy.stop_points,
            limit=limit,
        )
    except (LabelingError, OSError, ValueError) as exc:
        typer.echo(f"label diagnostic error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    labels = result.labels.labels
    typer.echo(
        json.dumps(
            {
                "path": result.path.as_posix(),
                "feature_snapshot_count": result.feature_snapshot_count,
                "candidate_timestamp_count": result.labels.candidate_timestamp_count,
                "eligible_timestamp_count": result.labels.eligible_timestamp_count,
                "skipped_timestamp_count": result.labels.skipped_timestamp_count,
                "label_count": len(labels),
                "outcome_counts": result.labels.outcome_counts,
                "examples": [
                    {
                        "timestamp_utc": label.timestamp_utc.isoformat(),
                        "side": label.side.value,
                        "entry_price": label.entry_price,
                        "target_price": label.target_price,
                        "stop_price": label.stop_price,
                        "outcome": label.outcome.value,
                        "outcome_timestamp_utc": (
                            label.outcome_timestamp_utc.isoformat()
                            if label.outcome_timestamp_utc
                            else None
                        ),
                        "time_to_outcome_seconds": label.time_to_outcome_seconds,
                    }
                    for label in labels[:4]
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


def _build_ml_datasets(session: Path, limit: int | None, config: Path) -> tuple[Any, Any]:
    settings = load_config(config)
    labeled = process_recorded_session_labels(
        session,
        target_points=settings.strategy.target_points,
        stop_points=settings.strategy.stop_points,
        limit=limit,
    )
    datasets = build_datasets(labeled.snapshots, labeled.labels.labels)
    return labeled, datasets


@app.command("dataset-diagnostic")
def dataset_diagnostic(
    session: Path = typer.Argument(..., help="Recorded T2 Parquet session"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    limit: int | None = typer.Option(None, "--limit", min=1),
) -> None:
    """Build and summarize the reproducible T6 LONG/SHORT datasets."""
    try:
        labeled, result = _build_ml_datasets(session, limit, config)
    except (DatasetError, LabelingError, OSError, ValueError) as exc:
        typer.echo(f"dataset diagnostic error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        json.dumps(
            {
                "path": labeled.path.as_posix(),
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "sides": {
                    side.value: {
                        "sample_count": dataset.sample_count,
                        "class_counts": dataset.class_counts,
                    }
                    for side, dataset in result.datasets.items()
                },
                "excluded_outcome_counts": {
                    outcome.value: count
                    for outcome, count in result.excluded_outcome_counts.items()
                },
                "skipped_missing_feature_count": result.skipped_missing_feature_count,
                "skipped_missing_snapshot_count": result.skipped_missing_snapshot_count,
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("train-diagnostic")
def train_diagnostic(
    session: Path = typer.Argument(..., help="Recorded T2 Parquet session"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    model_root: Path = typer.Option(Path("models"), "--model-root"),
    model_id: str | None = typer.Option(None, "--model-id"),
    seed: int = typer.Option(7, "--seed"),
    limit: int | None = typer.Option(None, "--limit", min=1),
) -> None:
    """Train/evaluate both baseline classifiers and register a local version."""
    try:
        labeled, result = _build_ml_datasets(session, limit, config)
        models = []
        split_counts = {}
        for side in (LabelSide.LONG, LabelSide.SHORT):
            dataset = result.datasets[side]
            split = split_temporal(dataset)
            split_counts[side.value] = {
                "train": split.train.sample_count,
                "validation": split.validation.sample_count,
                "test": split.test.sample_count,
            }
            models.append(train_baseline(dataset, split, seed=seed))
        version_id = model_id or f"baseline-{labeled.path.stem}"
        registered_path = ModelRegistry(model_root).register(
            models, result.datasets.values(), model_id=version_id
        )
    except (DatasetError, InsufficientTrainingDataError, LabelingError, OSError, ValueError) as exc:
        typer.echo(
            json.dumps(
                {
                    "status": "insufficient_data",
                    "reason": str(exc),
                    "dataset_schema_version": DATASET_SCHEMA_VERSION,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    typer.echo(
        json.dumps(
            {
                "status": "trained",
                "model_path": registered_path.as_posix(),
                "model_id": version_id,
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
                "split_counts": split_counts,
                "models": {
                    model.side.value: {
                        "sample_counts": model.sample_counts,
                        "class_counts": model.class_counts,
                        "metrics": model.metrics,
                    }
                    for model in models
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("replay-trading")
def replay_trading_diagnostic(
    session: Path = typer.Argument(..., help="Recorded T2 Parquet session"),
    model: Path = typer.Argument(..., help="Versioned local model bundle"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    speed: str = typer.Option("MAX", "--speed"),
    limit: int | None = typer.Option(None, "--limit", min=1),
) -> None:
    """Replay features, model decisions, and simulated TP/SL trades."""
    try:
        settings = load_config(config)
        result = replay_trading(
            str(session),
            load_model_bundle(model),
            Strategy.for_model(
                settings.strategy,
                settings.exploration,
                model_maturity=_model_maturity(model),
            ),
            SimulatedExecution(
                quantity=settings.execution.quantity,
                target_points=settings.strategy.target_points,
                stop_points=settings.strategy.stop_points,
            ),
            speed=speed,
            limit=limit,
            lifecycle=OpportunityLifecycle(settings.exploration.post_exit_cooldown_seconds),
        )
    except (ConfigError, PredictorLoadError, ReplaySourceError, OSError, ValueError) as exc:
        typer.echo(f"replay trading error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        json.dumps(
            {
                "path": result.path.as_posix(),
                "speed": result.speed,
                "metrics": result.metrics,
                "decisions": [
                    {
                        "timestamp_utc": record.prediction.timestamp_utc.isoformat(),
                        "model_id": record.prediction.model_id,
                        "p_long": record.prediction.p_long,
                        "p_short": record.prediction.p_short,
                        "decision": record.decision.side.value,
                        "confidence": record.decision.confidence,
                        "reason_codes": record.decision.reason_codes,
                        "entry_blocked": record.entry_blocked,
                    }
                    for record in result.decisions
                ],
                "trades": [
                    {
                        "trade_id": trade.trade_id,
                        "side": trade.side.value,
                        "quantity": trade.quantity,
                        "entry_price": trade.entry_price,
                        "target_price": trade.target_price,
                        "stop_price": trade.stop_price,
                        "opened_timestamp_utc": trade.opened_timestamp_utc.isoformat(),
                        "closed_timestamp_utc": (
                            trade.closed_timestamp_utc.isoformat()
                            if trade.closed_timestamp_utc
                            else None
                        ),
                        "exit_price": trade.exit_price,
                        "outcome": trade.outcome.value,
                        "gross_points": trade.gross_points,
                    }
                    for trade in result.trades
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("mature")
def mature_diagnostic(
    sessions: list[Path] = typer.Argument(..., help="Recorded T2 Parquet sessions"),
    baseline_model: Path = typer.Option(..., "--baseline-model"),
    model_root: Path = typer.Option(Path("models"), "--model-root"),
    report_root: Path = typer.Option(Path("runs"), "--report-root"),
    candidate_id: str = typer.Option(..., "--candidate-id"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    seed: int = typer.Option(7, "--seed"),
    feature_schema_version: str = typer.Option("features-v0", "--feature-schema"),
) -> None:
    """Train, replay, and compare a candidate model offline."""
    try:
        result = mature(
            sessions,
            baseline_model=baseline_model,
            model_root=model_root,
            report_root=report_root,
            candidate_id=candidate_id,
            config=load_config(config),
            seed=seed,
            feature_schema_version=feature_schema_version,
        )
    except (ConfigError, LearningError, OSError, ValueError) as exc:
        typer.echo(json.dumps({"status": "insufficient_data", "reason": str(exc)}, indent=2))
        return
    typer.echo(
        json.dumps(
            {
                "status": "completed",
                "candidate_model_path": result.candidate_path.as_posix(),
                "comparison_report_path": result.report_path.as_posix(),
                "report": result.report,
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("activate-model")
def activate_model(
    candidate: Path = typer.Argument(..., help="Validated candidate model bundle"),
    model_root: Path = typer.Option(Path("models"), "--model-root"),
) -> None:
    """Atomically make a candidate bundle the active live model."""
    try:
        active = ModelRegistry(model_root).activate(candidate)
    except (OSError, ValueError) as exc:
        typer.echo(f"model activation error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps({"status": "activated", "active_model": active.as_posix()}))


@app.command("learn-background")
def learn_background(
    sessions: list[Path] | None = typer.Argument(
        None, help="Optional recorded sessions for candidate learning"
    ),
    baseline_model: Path = typer.Option(..., "--baseline-model"),
    candidate_id: str = typer.Option(..., "--candidate-id"),
    model_root: Path = typer.Option(Path("models"), "--model-root"),
    report_root: Path = typer.Option(Path("runs"), "--report-root"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    seed: int = typer.Option(7, "--seed"),
    experience_root: Path | None = typer.Option(None, "--experience-root"),
    feature_schema_version: str = typer.Option("features-v0", "--feature-schema"),
) -> None:
    """Run candidate learning in an isolated local process."""
    try:
        stores = ExperienceStore.discover(experience_root) if experience_root is not None else ()
        activation_timestamp = (
            ModelRegistry(model_root).lifecycle_summary().get("activation_timestamp")
        )
        since = datetime.fromisoformat(activation_timestamp) if activation_timestamp else None
        settings = load_config(config)
        worker = start_learning_if_due(
            sessions or (),
            experience_stores=stores,
            since=since,
            baseline_model=baseline_model,
            model_root=model_root,
            report_root=report_root,
            candidate_id=candidate_id,
            config=settings,
            seed=seed,
            feature_schema_version=feature_schema_version,
        )
        if worker is None:
            typer.echo(
                json.dumps({"status": "not_due", "reason": "minimum REAL experience not reached"})
            )
            return
        worker.join()
        result = worker.result(timeout=1)
    except (ConfigError, LearningError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(json.dumps({"status": "failed", "reason": str(exc)}))
        return
    typer.echo(
        json.dumps(
            {
                "status": "completed",
                "candidate_model_path": result.candidate_path.as_posix(),
                "comparison_report_path": result.report_path.as_posix(),
            },
            sort_keys=True,
        )
    )


@app.command("live-observe")
def live_observe(
    model: Path | None = typer.Argument(None, help="Optional model override"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    model_root: Path = typer.Option(Path("models"), "--model-root"),
    symbol: str | None = typer.Option(None, "--symbol"),
    ticks: int = typer.Option(10, "--ticks", min=1, max=100000),
    seconds: float = typer.Option(5.0, "--seconds", min=0.1, max=86400.0),
    poll_interval: float = typer.Option(0.1, "--poll-interval", min=0.0, max=10.0),
) -> None:
    """Run bounded read-only live inference and emit compact telemetry."""
    resources = ExitStack()
    adapter = Mt5Adapter()
    experience_store: ExperienceStore | None = None
    try:
        settings = load_config(config)
        adapter = _configured_mt5_adapter(settings)
        experience_store = ExperienceStore(
            settings.storage.data_dir,
            session_id=f"live-{uuid4().hex}",
            origin="REAL",
            load_existing=False,
        )
        adapter.connect()
        model_source = resolve_live_model(
            model,
            model_root=model_root,
            loader=load_model_bundle,
            account_is_demo=getattr(adapter, "is_demo_account", None),
        )
        predictor = model_source.predictor
        root = symbol or settings.instrument.root
        selection = select_instrument(adapter, root)
        selected = selection.symbol
        evidence_lane = BackgroundLane("cli-evidence", batch_context=experience_store.durable_batch)
        resources.callback(evidence_lane.close)
        explanation_lane = BackgroundLane(
            "cli-explanation", coalesce=True, min_interval_seconds=0.1
        )
        resources.callback(explanation_lane.close)

        result = observe_live(
            adapter,
            selected.name,
            predictor,
            Strategy.for_model(
                settings.strategy,
                settings.exploration,
                model_maturity=_model_maturity(model_source.path),
            ),
            max_ticks=ticks,
            duration_seconds=seconds,
            poll_interval=poll_interval,
            experience_store=experience_store,
            target_points=settings.strategy.target_points,
            stop_points=settings.strategy.stop_points,
            model_refresh=model_source.refresh,
            evidence_lane=evidence_lane,
            explanation_lane=explanation_lane,
        )
    except (
        ConfigError,
        LiveInferenceError,
        LiveModelResolutionError,
        Mt5Error,
        PredictorLoadError,
        OSError,
        ValueError,
    ) as exc:
        typer.echo(f"live observation error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        try:
            resources.close()
        finally:
            adapter.close()
    typer.echo(
        json.dumps(
            {
                "model_id": result.model_id,
                "model_path": model_source.path.as_posix(),
                "model_refresh_error": model_source.last_refresh_error,
                "symbol": result.symbol,
                "selection": selection.rationale,
                "events_observed": result.events_observed,
                "ready_feature_snapshots": result.ready_feature_snapshots,
                "eligible_opportunities": result.eligible_opportunities,
                "predictor_invocations": result.predictor_invocations,
                "successful_predictions": result.successful_predictions,
                "predictions": result.predictions,
                "matured_real_examples": result.matured_real_examples,
                "pending_real_examples": result.pending_real_examples,
                "readiness_blockers": result.readiness_blockers,
                "decision_counts": result.decision_counts,
                "first_event_timestamp_utc": (
                    result.first_event_timestamp_utc.isoformat()
                    if result.first_event_timestamp_utc
                    else None
                ),
                "last_event_timestamp_utc": (
                    result.last_event_timestamp_utc.isoformat()
                    if result.last_event_timestamp_utc
                    else None
                ),
                "inference_latency_ms": result.inference_latency_ms,
                "schema_compatible": result.schema_compatible,
                "observations": [
                    {
                        "timestamp_utc": observation.timestamp_utc.isoformat(),
                        "model_id": observation.model_id,
                        "p_long": observation.p_long,
                        "p_short": observation.p_short,
                        "decision": observation.decision.value,
                        "confidence": observation.confidence,
                    }
                    for observation in result.observations
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("context-diagnostic")
def context_diagnostic(
    session: Path = typer.Argument(..., help="Recorded T2 Parquet session"),
    model: Path | None = typer.Option(None, "--model"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    limit: int | None = typer.Option(None, "--limit", min=1),
) -> None:
    """Inspect derived context nodes and optional replay-linked experience."""
    try:
        replay_result = replay_session(session, speed="MAX", limit=limit)
        graphs = tuple(
            build_context_graph(snapshot, session.stem) for snapshot in replay_result.snapshots
        )
        aggregator = PatternExperienceAggregator()
        linked = None
        if model is not None:
            settings = load_config(config)
            linked = replay_trading(
                str(session),
                load_model_bundle(model),
                Strategy.for_model(
                    settings.strategy,
                    settings.exploration,
                    model_maturity=_model_maturity(model),
                ),
                SimulatedExecution(
                    quantity=settings.execution.quantity,
                    target_points=settings.strategy.target_points,
                    stop_points=settings.strategy.stop_points,
                ),
                lifecycle=OpportunityLifecycle(settings.exploration.post_exit_cooldown_seconds),
            )
            decisions = {
                (record.prediction.timestamp_utc, record.decision.side.value): record
                for record in linked.decisions
            }
            outcomes = {
                (trade.opened_timestamp_utc, trade.side.value): trade for trade in linked.trades
            }
            for graph in graphs:
                for side in ("LONG", "SHORT", "NONE"):
                    record = decisions.get((graph.timestamp_utc, side))
                    if record is not None:
                        trade = outcomes.get((graph.timestamp_utc, side))
                        aggregator.observe(
                            graph,
                            session_id=session.stem,
                            model_id=record.prediction.model_id,
                            side=side,
                            outcome=trade.outcome.value if trade else None,
                            gross_points=trade.gross_points if trade else 0.0,
                        )
        summaries = aggregator.summaries()
    except (ConfigError, ReplaySourceError, PredictorLoadError, OSError, ValueError) as exc:
        typer.echo(f"context diagnostic error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        json.dumps(
            {
                "schema_version": graphs[-1].schema_version,
                "path": replay_result.path.as_posix(),
                "graph_count": len(graphs),
                "current_graph": graphs[-1].to_dict(),
                "patterns": [
                    summary.__dict__
                    if hasattr(summary, "__dict__")
                    else {
                        "context_id": summary.context_id,
                        "occurrence_count": summary.occurrence_count,
                        "long_observations": summary.long_observations,
                        "short_observations": summary.short_observations,
                        "wins": summary.wins,
                        "losses": summary.losses,
                        "gross_points": summary.gross_points,
                        "expectancy": summary.expectancy,
                        "model_ids": summary.model_ids,
                        "sessions": summary.sessions,
                    }
                    for summary in summaries[:10]
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("market-learning-diagnostic")
def market_learning_diagnostic(
    session: Path = typer.Argument(..., help="Recorded raw Parquet session"),
    labels: Path | None = typer.Option(None, "--labels", help="Optional labels JSONL stream"),
    predictions: Path | None = typer.Option(
        None, "--predictions", help="Optional predictions JSONL stream"
    ),
    decisions: Path | None = typer.Option(
        None, "--decisions", help="Optional decisions JSONL stream"
    ),
) -> None:
    """Derive causal market states and a non-mutating structural diagnostic."""
    try:
        linked_labels = []
        if labels is not None:
            for line in labels.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("origin", "REAL") != "REAL":
                    continue
                linked_labels.append(
                    OpportunityLabel(
                        record.get("label_schema_version", "labels-v0"),
                        datetime.fromisoformat(record["timestamp_utc"]),
                        LabelSide(record["side"]),
                        float(record["entry_price"]),
                        float(record["target_price"]),
                        float(record["stop_price"]),
                        LabelOutcome(record["outcome"]),
                        datetime.fromisoformat(record["outcome_timestamp_utc"])
                        if record.get("outcome_timestamp_utc")
                        else None,
                        record.get("time_to_outcome_seconds"),
                        record.get("source_sequence"),
                        record.get("symbol_context"),
                        record.get("session_id"),
                    )
                )

        def records(path: Path | None) -> list[dict[str, object]]:
            if path is None:
                return []
            return [
                json.loads(line)
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]

        report = diagnose_recorded_session(
            session,
            linked_labels,
            predictions=records(predictions),
            decisions=records(decisions),
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"market learning diagnostic error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


@app.command("market-learning-historical")
def market_learning_historical(
    experience_root: Path = typer.Option(
        Path("data/experience"), "--experience-root", help="REAL experience JSONL directory"
    ),
) -> None:
    """Build an in-memory historical REAL market-memory report."""
    try:
        report = diagnose_real_history(experience_root)
    except (OSError, ValueError) as exc:
        typer.echo(f"historical market learning error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, default=str))


@app.command("live-trade")
def live_trade(
    model: Path | None = typer.Argument(None, help="Optional model override"),
    config: Path = typer.Option(Path("sn1per.yaml"), "--config", "-c"),
    model_root: Path = typer.Option(Path("models"), "--model-root"),
    symbol: str | None = typer.Option(None, "--symbol"),
    ticks: int = typer.Option(10, "--ticks", min=1, max=100000),
    seconds: float = typer.Option(5.0, "--seconds", min=0.1, max=86400.0),
    poll_interval: float = typer.Option(0.1, "--poll-interval", min=0.0, max=10.0),
    execution_mode: LiveExecutionMode | None = typer.Option(
        None,
        "--execution-mode",
        help="Select PRE_ATTACH_STOPS or DEMO-only POST_FILL_STOPS.",
    ),
) -> None:
    """Run bounded live inference and explicitly submit eligible MT5 entries."""
    resources = ExitStack()
    adapter = Mt5Adapter()
    executions: list[LiveExecutionResult] = []
    experience_store: ExperienceStore | None = None
    model_live: ModelLiveReadModel | None = None
    try:
        settings = load_config(config)
        adapter = _configured_mt5_adapter(settings)
        experience_store = ExperienceStore(
            settings.storage.data_dir,
            session_id=f"live-{uuid4().hex}",
            origin="REAL",
            load_existing=False,
        )
        model_live = ModelLiveReadModel(settings.storage.data_dir / "model_live.json")
        capabilities = adapter.connect()
        model_source = resolve_live_model(
            model,
            model_root=model_root,
            loader=load_model_bundle,
            account_is_demo=getattr(adapter, "is_demo_account", None),
        )
        predictor = model_source.predictor
        configured_execution_mode = execution_mode or LiveExecutionMode(
            settings.execution.mode_for_account(getattr(adapter, "is_demo_account", None))
        )
        root = symbol or settings.instrument.root
        selection = select_instrument(adapter, root)
        selected = selection.symbol
        execution = LiveExecution(
            adapter,
            selected.name,
            quantity=settings.execution.quantity,
            target_points=settings.strategy.target_points,
            stop_points=settings.strategy.stop_points,
            execution_mode=configured_execution_mode,
        )
        lifecycle = OpportunityLifecycle(settings.exploration.post_exit_cooldown_seconds)
        decision_sequence = model_live.last_cycle_sequence

        evidence_lane = BackgroundLane("cli-evidence", batch_context=experience_store.durable_batch)
        resources.callback(evidence_lane.close)
        explanation_lane = BackgroundLane(
            "cli-explanation", coalesce=True, min_interval_seconds=0.1
        )
        resources.callback(explanation_lane.close)

        def handle_decision(_event, prediction, decision) -> LiveExecutionResult:
            nonlocal decision_sequence
            decision_sequence += 1
            cycle_id = f"cycle-{decision_sequence:012d}"
            result = execution.execute(
                prediction,
                decision,
                cycle_id=cycle_id,
            )
            executions.append(result)
            if experience_store is not None:
                evidence_lane.submit(
                    experience_store.record_execution,
                    result,
                    provenance=_prediction_provenance(prediction, cycle_id),
                )
            return result

        result = observe_live(
            adapter,
            selected.name,
            predictor,
            Strategy.for_model(
                settings.strategy,
                settings.exploration,
                model_maturity=_model_maturity(model_source.path),
            ),
            max_ticks=ticks,
            duration_seconds=seconds,
            poll_interval=poll_interval,
            decision_handler=handle_decision,
            experience_store=experience_store,
            target_points=settings.strategy.target_points,
            stop_points=settings.strategy.stop_points,
            model_refresh=model_source.refresh,
            evidence_lane=evidence_lane,
            explanation_lane=explanation_lane,
            lifecycle=lifecycle,
            cycle_handler=model_live.update_cycle,
            enrichment_handler=model_live.enrich_cycle,
            cycle_sequence_start=model_live.last_cycle_sequence,
        )
    except (
        ConfigError,
        LiveInferenceError,
        LiveModelResolutionError,
        Mt5Error,
        PredictorLoadError,
        OSError,
        ValueError,
    ) as exc:
        typer.echo(f"live trade error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        try:
            resources.close()
        finally:
            adapter.close()
            if model_live is not None:
                model_live.close()
    accepted = [item for item in executions if item.status is LiveExecutionStatus.ACCEPTED]
    actionable = [item for item in executions if item.side is not DecisionSide.NONE]
    status = "EXECUTED" if accepted else "NO_OPPORTUNITY" if not actionable else "NO_EXECUTION"
    typer.echo(
        json.dumps(
            {
                "status": status,
                "model_id": result.model_id,
                "model_path": model_source.path.as_posix(),
                "model_refresh_error": model_source.last_refresh_error,
                "symbol": result.symbol,
                "selection": selection.rationale,
                "execution_mode": configured_execution_mode.value,
                "capabilities": {
                    "connected": capabilities.connected,
                    "trade_allowed": capabilities.trade_allowed,
                    "expert_advisors_allowed": capabilities.expert_advisors_allowed,
                },
                "symbol_capabilities": {
                    "tick_size": selected.tick_size,
                    "digits": selected.digits,
                    "volume_min": selected.volume_min,
                    "volume_max": selected.volume_max,
                    "volume_step": selected.volume_step,
                    "filling_mode": selected.filling_mode,
                },
                "events_observed": result.events_observed,
                "ready_feature_snapshots": result.ready_feature_snapshots,
                "eligible_opportunities": result.eligible_opportunities,
                "predictor_invocations": result.predictor_invocations,
                "successful_predictions": result.successful_predictions,
                "predictions": result.predictions,
                "readiness_blockers": result.readiness_blockers,
                "decision_counts": result.decision_counts,
                "executions": [
                    {
                        "status": item.status.value,
                        "model_id": item.model_id,
                        "symbol": item.symbol,
                        "side": item.side.value,
                        "reason": item.reason,
                        "quantity": item.quantity,
                        "entry_price": item.entry_price,
                        "target_price": item.target_price,
                        "stop_price": item.stop_price,
                        "retcode": item.retcode,
                        "order_id": item.order_id,
                        "deal_id": item.deal_id,
                        "filling_mode": item.filling_mode,
                        "check_attempted": item.order_check_attempted,
                        "order_check_retcode": item.order_check_retcode,
                        "order_check_comment": item.order_check_comment,
                        "order_check_result": item.order_check_result,
                        "submission_attempted": item.submission_attempted,
                        "submission_retcode": item.submission_retcode,
                        "submission_comment": item.submission_comment,
                        "submission_result": item.submission_result,
                        "position_count_before": item.position_count_before,
                        "reconciled_position_count": item.reconciled_position_count,
                        "decision_timestamp_utc": item.decision_timestamp_utc,
                        "submission_timestamp_utc": item.submission_timestamp_utc,
                        "p_long": item.p_long,
                        "p_short": item.p_short,
                        "eligible": item.eligible,
                        "reason_codes": list(item.reason_codes),
                        "accepted_submission_timestamp_utc": item.accepted_submission_timestamp_utc,
                        "pending_age_seconds": item.pending_age_seconds,
                        "reconciliation_attempts": item.reconciliation_attempts,
                        "last_reconciled_position_count": item.last_reconciled_position_count,
                        "reconciliation_state": item.reconciliation_state,
                        "guard_cleared_timestamp_utc": item.guard_cleared_timestamp_utc,
                        "diagnostic_code": item.diagnostic_code,
                        "diagnostics": item.diagnostics,
                        "execution_id": item.execution_id,
                        "execution_mode": item.execution_mode.value,
                        "execution_state": item.execution_state,
                        "actual_fill_price": item.actual_fill_price,
                        "slippage_points": item.slippage_points,
                        "actual_target_price": item.actual_target_price,
                        "actual_stop_price": item.actual_stop_price,
                        "actual_target_distance_points": item.actual_target_distance_points,
                        "actual_stop_distance_points": item.actual_stop_distance_points,
                        "protection_attempts": item.protection_attempts,
                        "unprotected_exposure_seconds": item.unprotected_exposure_seconds,
                    }
                    for item in executions
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    app()


def main() -> None:
    """Launch the Sn1per command-line interface."""
    app()
