# Sn1per

Sn1per is a local-first, event-driven trading and machine-learning platform for
the Brazilian WIN futures instrument through MetaTrader 5 (MT5). It ingests
market events, computes causal features, produces explainable local model
predictions, converts them into strategy decisions, and records the evidence
needed for replay and learning.

Sn1per is an engineering and research project. It does not promise
profitability and is not production-ready for REAL trading.

## Why Sn1per exists

Scalping decisions need a short, observable path from market data to action.
Sn1per keeps that path local and deterministic so that a historical session can
be replayed through the same market, feature, intelligence, strategy, and
outcome pipeline used by live observation. Models are versioned and their
decisions retain provenance instead of becoming opaque trade signals.

## Main capabilities

- MT5 market-data discovery for the configured logical instrument and symbol.
- Incremental, causal Feature Engine with V0 and `features-v1` schemas.
- Local XGBoost model loading and versioned model registry.
- Intelligence V2 with separate directional and setup-quality stages.
- Chronological replay, causal TP/SL labels, and simulated execution.
- REAL experience recording, offline candidate learning, and explicit promotion
  or rollback.
- Read-only status, diagnostics, Model Live telemetry, and Streamlit Cockpit.
- MT5 execution with one-position reconciliation and explicit stop-protection
  modes.

## High-level architecture

```text
MT5 or recorded session
        ↓
Market adapter / Replay source
        ↓
Incremental Feature Engine
        ↓
Market Intelligence (Directional Core + Confidence/Context + Fusion)
        ↓
Strategy (LONG / SHORT / NONE)
        ↓
Simulated execution or MT5 execution
        ↓
Outcomes → Experience Memory → offline learning → versioned model registry
```

The domain contracts do not depend directly on MT5, XGBoost, storage, or the
Cockpit. LIVE and REPLAY share the same causal core; only the event source and
execution adapter change.

## Intelligence V2 concept

Intelligence V2 behaves as two evidence channels:

1. The Directional Core estimates where price pressure points using trend,
   momentum, VWAP, and directional price structure.
2. The Confidence / Context Engine estimates whether that setup is trustworthy
   using volume, liquidity, candle structure, microstructure, volatility,
   market-structure quality, session context, and relative activity.
3. Fusion preserves the directional probabilities and combines direction with
   setup quality into `NO_DIRECTION`, `LOW_QUALITY`, `ELIGIBLE`, or
   `HIGH_QUALITY`.
4. Strategy remains the authority that decides whether to act.

Session Context cannot choose LONG or SHORT. Confidence cannot manufacture or
invert direction. The typed contracts and restricted feature views enforce
these boundaries and retain deterministic JSON provenance.

## Technology stack

- Python 3.11 or newer.
- Typer CLI and PyYAML configuration.
- Polars and NumPy-compatible scientific tooling.
- XGBoost for the initial local model implementation.
- Pytest and Ruff for validation.
- MetaTrader5 Python integration for Windows live connectivity.
- Streamlit for the local read-only Operations Cockpit.

## Quick start

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,mt5]"
python -m sn1per config-check
```

On non-Windows development environments, install `.[dev]` for replay and
offline work. The `mt5` extra and a running MT5 terminal are required for live
MT5 connectivity.

## Requirements

Offline development requires Python 3.11+, the project dependencies, and a
working local filesystem. Live market access additionally requires Windows,
the MetaTrader5 Python package, a running and authorized MT5 terminal, and a
tradable symbol resolved from the configured instrument root. The repository
does not contain credentials, model bundles, market data, or account state.

## Configuration

The versioned `sn1per.yaml` is the safe starting point. It uses relative paths
and contains no credentials. The main sections configure the instrument,
strategy barriers and thresholds, execution modes, exploratory calibration,
model resolution, storage, learning minimums, and optional session context.

Validate changes before running:

```powershell
python -m sn1per config-check --config sn1per.yaml
```

See [docs/configuration.md](docs/configuration.md) for the public configuration
contract and [SECURITY.md](SECURITY.md) for values that must remain local.

## How to run

Use the read-only checks first:

```powershell
python -m sn1per status --config sn1per.yaml
python -m sn1per mt5-diagnostic --config sn1per.yaml
```

For a bounded read-only live inference sample:

```powershell
python -m sn1per live-observe --config sn1per.yaml --ticks 100 --seconds 30
```

To run the complete operational runtime, which can observe, record, and invoke
the configured execution/learning paths:

```powershell
python -m sn1per run --config sn1per.yaml --ticks 1000
```

`live-trade` explicitly submits eligible MT5 entries and should only be used
after the account, symbol, model, and execution mode have been verified:

```powershell
python -m sn1per live-trade --config sn1per.yaml --ticks 100
```

For offline work, record a bounded session and replay the path printed by the
recorder:

```powershell
python -m sn1per record-ticks --config sn1per.yaml --ticks 1000 --seconds 60
python -m sn1per replay data/<recorded-session>.parquet --speed MAX
python -m sn1per replay-trading data/<recorded-session>.parquet models/<bundle>
```

The data and model paths above are local examples and must not be committed.
The full command list is available with `python -m sn1per --help`.

## Cockpit

Launch the local read-only Operations Cockpit with:

```powershell
python -m sn1per cockpit --config sn1per.yaml --port 8501
```

It reads the local status bridge and bounded telemetry. It does not connect to
MT5, submit orders, mutate models, or trigger learning by itself.

## Testing

Run the repository checks from the activated environment:

```powershell
pytest
ruff check .
git diff --check
```

The test suite covers causal features, replay determinism, model contracts,
Intelligence V2 boundaries, execution adapters, lifecycle behavior, and CLI
contracts.

## Current project maturity

The current Intelligence V2 authority is **EXPLORATORY / DEMO exploration**.
In the current local deployment, DEMO uses the V2 bundle identified as
`intelligence-v2-real-20260917-r1`. REAL resolution remains protected by the
pinned previous V1 fallback when the active bundle is marked as DEMO-only.
Model bundles and pointers are local runtime state, not public source files.

## Limitations

- No performance, profitability, or risk outcome is guaranteed.
- Current V2 evidence and maturity are limited; exploratory calibration is not
  evidence of production readiness.
- MT5 availability, symbol capabilities, tick quality, fills, slippage, and
  broker rules affect live behavior.
- Model training and promotion require sufficient REAL evidence and temporal
  evaluation; repeating a session is not a new independent market session.
- The default stop and target are configured controls, not a guarantee that a
  broker will fill at those prices.

## Repository structure

```text
src/sn1per/domain/       typed domain contracts and Intelligence V2
src/sn1per/market/       market events, recording, coverage, sessions
src/sn1per/features/     incremental causal feature engine and schemas
src/sn1per/ml/           predictors, V2 branches, fusion, registry, metrics
src/sn1per/strategy/     decisions and opportunity lifecycle
src/sn1per/execution/    simulated and MT5 execution boundaries
src/sn1per/replay/       chronological replay and replay trading
src/sn1per/experience/   append-only experience and outcome evidence
src/sn1per/cockpit/      local read-only Streamlit views
src/sn1per/cli.py        Typer command-line entry point
tests/                   unit and performance checks
mql5/                    MT5-side support artifacts
docs/                    public product and architecture documentation
```

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md), then read the relevant
architecture and safety pages in [docs](docs/architecture.md). Security issues
and secret-handling expectations are documented in [SECURITY.md](SECURITY.md).

## License

Sn1per is distributed under the [Apache License 2.0](LICENSE).
