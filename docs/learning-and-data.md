# Learning and data

Sn1per treats raw market history as factual memory and features, labels,
predictions, and models as versioned interpretations. Runtime data is local and
ignored by Git.

## From ticks to features

MT5 ticks carry bid, ask, last, volume, timestamps, symbol information, and
optional session context. `record-ticks` stores bounded raw sessions as local
Parquet. The incremental Feature Engine consumes events in timestamp order,
maintains bounded rolling state, and emits causal snapshots with quality flags.
The same engine is used in live observation and replay.

## Labels and barriers

The offline labeler is the only component allowed to inspect later events. For
each eligible LONG or SHORT candidate it checks the configured target and stop
barriers in chronological order. The default shape is +50 points target and
-25 points stop. Outcomes can be TP, SL, unresolved/censored, or ambiguous when
the available granularity cannot establish which barrier occurred first.

Online features and decisions never read those future outcomes. Raw data is not
rewritten when features or labels change; a new schema or artifact records a new
interpretation.

## Anchors, session weighting, and targets

The Intelligence V2 preparation flow uses causal REAL experience anchors,
explicit session IDs, and session-aware weighting. Anchors preserve the
directional and confidence/context views of the same prediction identity.
Directional target preparation and M1D training use chronological sessions and
keep unresolved-only sessions visible rather than treating them as successful
experience. Session weighting prevents a long or unusually dense session from
silently dominating the sample count.

## OOF confidence training

Setup-confidence training must not train on a directional hypothesis that was
produced using the same labels it is being evaluated against. The current
confidence training script, `scripts/iv2_m1f_train_confidence.py`, builds rows
from strictly causal M1D out-of-fold hypotheses, uses confidence/context
features only, and evaluates chronologically held-out sessions. The resulting
model is side-neutral: it estimates setup quality and has no direction output.

Training code accepts finalized REAL evidence for the confidence authority.
Synthetic data can help test mechanics, calibrate bounded tooling, and exercise
coverage paths, but it is not a substitute for REAL market evidence or a reason
to promote a model.

## Replay and continuous learning

Replay re-emits a historical session in order and runs the current model
through the shared pipeline. A newer model may rediscover, reject, or discover
different opportunities on the same session. Replaying the same session many
times does not increase the count of independent market sessions.

Live experience is recorded through the append-only `ExperienceStore` with
explicit origins such as `REAL`, `HISTORICAL`, or `SYNTHETIC`. The learning
process runs separately from live inference and starts only when the configured
minimum of new finalized REAL examples is available. Training therefore does
not mutate the booster serving the live process.

## Registry, candidate, ACTIVE, and rollback

Candidate bundles are written under the local `models/` root with metadata,
feature and dataset schema versions, training sessions, metrics, origins, and
known limitations. Registration records a candidate; it does not activate it.

`ModelRegistry.activate` validates the candidate and atomically updates
`models/ACTIVE`, preserving the previous pointer in `models/PREVIOUS_ACTIVE`.
Lifecycle events are recorded separately. A failed or rejected candidate can be
archived without mutating the active bundle, and the previous model remains
available for rollback/fallback.

Live model resolution uses an explicit CLI override when provided, otherwise
the one ACTIVE pointer. If the active bundle is marked DEMO-only and the
connected account is REAL, the process pins the previous model rather than
hot-swapping exploratory V2 into that session.

## What is authoritative

REAL finalized market outcomes are the authority for learning and promotion.
Temporal/session-aware validation, model provenance, feature schema, label
schema, seeds, and comparison reports are required to interpret a candidate.
No single win rate, replay count, or synthetic run establishes maturity.
