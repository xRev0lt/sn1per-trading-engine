# Sn1per architecture

Sn1per is a local-first modular monolith. The architecture keeps the hot path
short while leaving MT5, model implementations, storage, and the UI behind
boundaries that can be tested independently.

## Product flow

```text
MT5 terminal or historical file
          ↓
Market adapter / Replay source
          ↓
MarketEvent → Feature Engine → FeatureSnapshot
          ↓
Market Intelligence
  Directional Core
  Confidence / Context Engine
  V2 Fusion
          ↓
Strategy → Decision
          ↓
Simulated execution or MT5 Execution adapter
          ↓
Outcomes and execution evidence
          ↓
Experience Memory / learning process
          ↓
Candidate model → evaluation → explicit registry promotion or rollback
          ↓
Cockpit, status bridge, and model-live telemetry
```

LIVE and REPLAY use the same causal Feature Engine, predictor boundary,
Strategy, lifecycle, and outcome semantics. A replay does not replay a saved
list of opportunities; it reprocesses events with the selected model.

## Major modules

| Area | Current ownership |
| --- | --- |
| `src/sn1per/adapters/mt5.py` | Lazy MetaTrader5 integration, symbol/capability discovery, ticks, positions, orders, fills, and broker-specific normalization. |
| `src/sn1per/market/` | Market events, recording, historical coverage, synthetic fixtures, session identity, and market profiles. |
| `src/sn1per/features/` | Incremental causal feature state and versioned V0/V1 schemas. It cannot read future labels. |
| `src/sn1per/domain/` | Dependency-light contracts for events, snapshots, predictions, decisions, explanations, and Intelligence V2. |
| `src/sn1per/ml/` | Predictor adapters, XGBoost implementation, directional/context branches, fusion, metrics, datasets, and model registry. |
| `src/sn1per/strategy/` | Probability-to-action conversion and causal opportunity/thesis lifecycle. |
| `src/sn1per/execution/` | Quote-aware replay execution and MT5 live order submission/protection. |
| `src/sn1per/replay/` | Chronological replay clocks, sources, and replay trading. |
| `src/sn1per/labels/` | Offline TP/SL barrier labels; this is the allowed future-looking boundary. |
| `src/sn1per/experience/` | Append-only evidence streams for market events, opportunities, executions, trades, and labels. |
| `src/sn1per/learning/` | Isolated candidate learning, comparison, and promotion coordination. |
| `src/sn1per/cockpit/` and `src/sn1per/telemetry/` | Read-only operational and model-live views over bounded local state. |
| `src/sn1per/cli.py` | Typer entry point that composes the existing modules into diagnostics and runtime commands. |

## Boundary rules

The domain must not depend directly on MT5, broker identity, account type,
XGBoost, storage technology, or Streamlit. The MT5 adapter is the authority for
live positions and execution state. The local predictor is the authority for
probability estimates. Strategy is the authority for action. Learning runs in a
separate process and does not mutate the predictor serving a live session.

DEMO and REAL do not create separate business logic. The runtime discovers
terminal capabilities, resolves an instrument, selects the configured
execution mode, and records the result. A REAL fallback for a DEMO-only model
is a model-resolution safety policy, not a second intelligence pipeline.

## Observability and provenance

Predictions and execution records retain timestamps, model identity, feature
schema, decision reasons, and relevant model/branch provenance. Intelligence V2
also retains directional and confidence drivers and fusion evidence. Raw market
history remains the factual source; features, patterns, labels, and models are
versioned interpretations of it.

## Cockpit boundary

The Streamlit Cockpit consumes the local status bridge and bounded telemetry.
It is an observer, not a trading gateway: opening it does not submit orders,
mutate models, or start learning.
