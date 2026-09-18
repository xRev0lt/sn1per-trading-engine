# Configuration

`sn1per.yaml` is a small, validated, public-safe configuration file. Use
relative paths from the repository or working directory. Do not put credentials,
account identifiers, broker session state, or absolute personal paths in it.

## Sections

```yaml
instrument:
  root: WIN
strategy:
  target_points: 50
  stop_points: 25
  long_threshold: 0.60
  short_threshold: 0.60
execution:
  quantity: 1
  max_positions: 1
  demo_mode: POST_FILL_STOPS
  real_mode: PRE_ATTACH_STOPS
exploration:
  enabled: true
  min_probability: 0.52
model:
  active: auto
storage:
  data_dir: ./data
  status_file: sn1per_status.json
learning:
  minimum_real_experience: 1
mt5:
  terminal: auto
  session_context_file: null
```

The checked-in file also contains optional exploratory thresholds, learning
comparison tolerances, and session-context settings. Run
`python -m sn1per config-check` after editing.

## Paths and model resolution

`storage.data_dir` is the local root for raw data and experience. The status
file is a local runtime bridge. `model.active: auto` resolves the model registry
at `models/ACTIVE`; it does not download a model. Use the CLI's `--model` or
`--model-root` options for an explicit local bundle or registry root.

The ACTIVE pointer and model bundles are ignored local state. A candidate is not
active merely because it exists: activation is an explicit registry operation,
and `PREVIOUS_ACTIVE` supports rollback/fallback.

## Strategy and execution

- `target_points` and `stop_points` are point distances, defaulting to +50 and
  -25 for a 1:2 target/stop shape.
- `long_threshold` and `short_threshold` are Strategy probability thresholds.
- `quantity` and `max_positions` are execution controls; the V0 execution path
  supports one Sn1per position at a time.
- `demo_mode` and `real_mode` select the execution mode based on the terminal's
  discovered account capability. `PRE_ATTACH_STOPS` sends entry protection with
  the order. `POST_FILL_STOPS` submits the entry first and attaches protection
  after fill; the live adapter rejects this mode outside DEMO.

The broker controls actual fills, accepted stop distances, slippage, and
execution retcodes. Configuration is not a guarantee of realized prices.

## Exploration

When enabled, exploratory thresholds and edge requirements are applied only to
models whose metadata says `EXPLORATORY`. They make early DEMO exploration
possible without changing the normal Strategy defaults. They do not make a
model mature or safe for REAL trading.

## DEMO and REAL

The core does not contain separate DEMO and REAL business logic. The adapter
discovers terminal capabilities and the runtime selects the configured mode.
Current local deployment policy treats the V2 bundle as DEMO exploration and
keeps REAL on the pinned previous V1 fallback when the active bundle is marked
DEMO-only. This is model-resolution policy, not a claim about model quality.

## Session context

`mt5.session_context_file` is optional and must point to a local, authoritative
session-context JSON source when used. The adapter validates identity, UTC
bounds, source, provenance, and quality flags. Session context is confidence /
context evidence in Intelligence V2; it must never directly select LONG or
SHORT.
