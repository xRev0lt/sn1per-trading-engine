# Getting started

This guide covers a safe first run. Start with configuration and diagnostics;
do not submit live orders until the terminal, symbol, model, and execution mode
are understood.

## Platform assumptions

Python 3.11 or newer is required. Replay, tests, feature diagnostics, and
offline model work can run without MT5. Live market access requires Windows, a
local MetaTrader 5 terminal, an authorized account, and the optional
`MetaTrader5` Python package. The adapter connects to the terminal already
available on the machine; Sn1per does not store account credentials.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,mt5]"
```

For non-Windows offline work, use `python -m pip install -e ".[dev]"`.

## Validate configuration

```powershell
python -m sn1per config-check --config sn1per.yaml
```

This reads and validates YAML without creating runtime files. Configuration
details are in [configuration.md](configuration.md).

## Diagnose MT5

With the terminal running and authorized:

```powershell
python -m sn1per mt5-diagnostic --config sn1per.yaml
python -m sn1per status --config sn1per.yaml
```

The diagnostic discovers the configured logical instrument root, reports
capabilities and symbol properties, and intentionally omits account identifiers.
If the optional dependency is absent or the terminal is unavailable, resolve
that locally before trying an operational command.

## Record and replay

`record-ticks` is a bounded, read-only MT5 sample and writes local Parquet
under the configured data directory:

```powershell
python -m sn1per record-ticks --config sn1per.yaml --ticks 1000 --seconds 60
```

Use the `path` returned by the command:

```powershell
python -m sn1per replay data/<recorded-session>.parquet --speed MAX
python -m sn1per features-diagnostic data/<recorded-session>.parquet
python -m sn1per labels-diagnostic data/<recorded-session>.parquet --config sn1per.yaml
```

Replay is chronological. `MAX` removes artificial sleep; it does not change
event order. Historical paths are local artifacts and must not be committed.

## Read-only live observation

After a local ACTIVE model is available:

```powershell
python -m sn1per live-observe --config sn1per.yaml --ticks 100 --seconds 30
```

This runs bounded live inference and emits compact telemetry without submitting
orders. `model.active: auto` resolves the local `models/ACTIVE` pointer. An
explicit model path can be passed as the optional positional argument.

## Cockpit

```powershell
python -m sn1per cockpit --config sn1per.yaml --port 8501
```

The Cockpit is read-only. It uses the status bridge and local telemetry; it is
not a substitute for terminal diagnostics or execution monitoring.

## Running and trading

`run` starts the complete operational runtime and may record evidence and
invoke background learning when configured:

```powershell
python -m sn1per run --config sn1per.yaml --ticks 1000
```

`live-trade` explicitly submits eligible entries through MT5:

```powershell
python -m sn1per live-trade --config sn1per.yaml --ticks 100
```

Use bounded `--ticks` or `--seconds` during development. Verify the resolved
model and execution mode first; REAL defaults to pre-attached stops and
`POST_FILL_STOPS` is restricted to DEMO by the execution adapter.

## Command verification

The commands documented here are registered in `src/sn1per/cli.py`. To inspect
the current interface rather than relying on a stale example:

```powershell
python -m sn1per --help
python -m sn1per <command> --help
```

The CLI may grow as diagnostics are added; unsupported legacy command names
should not be treated as current behavior.
