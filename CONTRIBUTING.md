# Contributing to Sn1per

Sn1per is a local-first trading and machine-learning project. Contributions
should make behavior more observable, deterministic, and compatible with the
current product and architecture sources of truth.

## Development setup

Use Python 3.11 or newer and work from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install `.[dev,mt5]` on Windows when the change needs the MetaTrader5 adapter.
Offline tests and replay should not require a live terminal or account.

## Code style and checks

Ruff is the repository lint and formatting convention. Run:

```text
ruff check .
pytest
git diff --check
```

Keep changes small and testable. Add or update the narrowest tests that prove a
changed contract, then run the full suite before opening a pull request.

## Branches and commits

Use descriptive branches such as `feature/<topic>`, `fix/<topic>`, or
`docs/<topic>`. Use concise imperative Conventional Commit-style subjects,
for example:

```text
feat: preserve replay causality for session labels
fix: reject stale MT5 position reconciliation
docs: clarify Intelligence V2 ownership
```

Keep unrelated cleanup out of a feature branch. Do not rewrite shared history,
force-push, or push directly to `main`.

## Pull requests

A pull request should explain the behavior changed, the source-of-truth or
contract it follows, and the checks run. Include compatibility notes when a
schema, model artifact, CLI command, or serialized record changes. Do not claim
profitability or production readiness without evidence that the repository does
not currently provide.

## Data, secrets, and generated artifacts

Never commit MT5 credentials, account or broker identifiers, tokens, private
keys, cookies, local terminal state, raw market data, Parquet, JSONL evidence,
SQLite databases, model bundles, replay output, logs, caches, screenshots, or
virtual environments. Keep them in the ignored local directories described by
`.gitignore`. If a sanitized fixture is genuinely required, keep it minimal and
document why it is safe and versioned.

## Determinism and compatibility

- Preserve chronological causality: future prices may be used by offline
  labeling only after the decision timestamp, never by online features.
- Keep LIVE and REPLAY on the same market, feature, intelligence, strategy, and
  outcome pipeline.
- Use temporal/session-aware validation for market data; do not use a random
  split as the primary evaluation.
- Keep raw market history immutable and preserve model, feature, label, and
  decision provenance.
- Preserve V0/V1 contracts and serialized compatibility unless the change
  explicitly introduces a versioned migration.

## Architectural invariants

- Directional Core owns LONG/SHORT/UNCERTAIN direction.
- Confidence / Context owns setup quality and cannot create or invert direction.
- Session Context is confidence/context evidence only; it cannot directly
  choose LONG or SHORT.
- Fusion must consume both typed branch contracts and cannot silently bypass
  either branch.
- Strategy owns the action decision (`LONG`, `SHORT`, or `NONE`).
- Execution remains behind the MT5/simulation boundary and is not a second
  strategy or model.
- MT5 is the authority for live positions, orders, and fills.
- REAL market evidence is the authority for learning and promotion decisions.
- DEMO/REAL differences belong to adapter capabilities and explicit execution
  modes, not duplicated business logic.

Read [docs/architecture.md](docs/architecture.md) and
[docs/market-intelligence.md](docs/market-intelligence.md) before changing a
cross-module contract.
