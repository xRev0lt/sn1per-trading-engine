# Market intelligence

Sn1per's current V2 architecture separates the question “where is price
pressure pointing?” from “how trustworthy is this setup right now?”. It is a
typed runtime boundary, not a claim that the current exploratory models are
statistically mature.

## Pipeline

```text
features-v1 snapshot
       ├── restricted DirectionalFeatureSet
       │       ↓
       │   DirectionalPrediction
       └── restricted ConfidenceContextFeatureSet
               ↓
           SetupConfidence
                    ↓
                 Fusion
                    ↓
             FusedPrediction → Strategy
```

The snapshot is partitioned into immutable owner-restricted views. Every
`features-v1` feature has exactly one explicit owner. There are currently no
`SHARED` features.

| Owner | Semantic evidence | Representative features |
| --- | --- | --- |
| `DIRECTIONAL` | Trend, momentum, VWAP, directional price structure | returns, momentum, price velocity, EMA distances/spreads/slopes/order, trend persistence/strength, VWAP relation/slope, `hh_hl_lh_ll` |
| `CONFIDENCE_CONTEXT` | Setup quality, regime, liquidity, and session context | candle geometry/sequences, volume, spread/tick activity, imbalance, realized volatility/regime, compression/expansion, session progress, relative activity, liquidity activity regime |
| `SHARED` | None currently | An omitted or newly shared feature is an architecture change, not a default. |

The authoritative mapping lives in
`src/sn1per/domain/intelligence_v2.py` and is validated by tests.

## Directional Core

The Directional Core receives only its owned feature view and emits a
`DirectionalPrediction` containing:

- `p_long_core` and `p_short_core`;
- `directional_edge = p_long_core - p_short_core`;
- `LONG`, `SHORT`, or `UNCERTAIN` direction;
- directional strength and directionally owned drivers;
- model and feature-schema provenance.

It cannot consume direct absolute session-time/progress features. An uncertain
core direction has zero directional strength and cannot be converted into a
side by another stage.

## Confidence / Context Engine

The side-neutral context model receives only its owned feature view and emits a
`SetupConfidence` containing confidence, opportunity quality, market regime,
quality scores for volume, liquidity, candle structure, microstructure,
volatility, and session context, plus context-owned drivers.

It has no direction field and cannot emit LONG or SHORT. Session Context is
therefore useful for saying that a setup is more or less trustworthy at a point
in the session, but it cannot choose a side.

## Fusion and actionability

V2 fusion requires matching prediction identity and timestamp from both branch
contracts. It preserves `p_long_core`, `p_short_core`, edge, and Directional Core
direction. Confidence affects setup quality and actionability, not direction.

The resulting `OpportunityState` is:

- `NO_DIRECTION`: the core is uncertain;
- `LOW_QUALITY`: direction exists but confidence is low;
- `ELIGIBLE`: direction and medium setup quality are present;
- `HIGH_QUALITY`: direction and high setup quality are present.

The fused contract carries `model_signal`, but it is an eligibility signal, not
an order. `Strategy` still applies configured probability and edge thresholds
and returns `LONG`, `SHORT`, or `NONE`. Execution only receives the resulting
decision.

The earlier probability-warping fusion remains a read-only compatibility path
for older serialized V2 evaluation artifacts. Current V2 fusion preserves the
directional probabilities.

## Explainability and provenance

Directional and confidence drivers remain separate. Model IDs, feature schema,
branch IDs, fusion schema/formula, prediction IDs, timestamps, quality states,
and fusion evidence can be serialized in deterministic JSON. This allows a
decision to be traced to the producing branch without suggesting that an
explanation is causal proof of profitability.

## Current maturity

The current V2 authority is `EXPLORATORY / DEMO_EXPLORATION`. It is intended to
measure behavior and gather evidence. It is not production-ready for REAL
trading, and low maturity should influence confidence/risk rather than silently
turning opportunity discovery off.
