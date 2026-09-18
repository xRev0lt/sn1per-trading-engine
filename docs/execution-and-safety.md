# Execution and safety

Sn1per separates the Strategy decision from the adapter that submits or
simulates it. The controls below reduce known operational hazards; they do not
guarantee fills, stops, availability, or safe trading under every broker or
terminal failure.

## Strategy versus Execution

Strategy receives a prediction and returns `LONG`, `SHORT`, or `NONE` with
reason codes. It applies probability and edge thresholds and honors an
explicit Intelligence V2 setup-quality suppression. It does not know MT5
retcodes, broker filling modes, account identifiers, or terminal APIs.

Execution validates the environment, resolves broker capabilities, reconciles
positions, constructs orders, observes fills, attaches protection, and records
the result. MT5 is the authority for live positions, orders, and fills.

## One position and lifecycle controls

The V0 path permits at most one Sn1per position. Live execution re-reads MT5
positions before submission and refuses a new entry when one already exists.
Replay simulation likewise never replaces an open trade.

After an exit, `post_exit_cooldown_seconds` defaults to two seconds. The
opportunity lifecycle also tracks a thesis/context identity and records reasons
such as blocked position, blocked cooldown, new thesis, or no directional
signal. These are explicit lifecycle controls, not hidden ML gates.

## TP/SL semantics

The defaults are a +50-point target and a -25-point stop, configured through
`strategy.target_points` and `strategy.stop_points`. LONG and SHORT prices are
constructed from the actual executable quote direction. In replay, LONG exits
use bid and SHORT exits use ask; simultaneous barriers are recorded as
ambiguous rather than guessed.

Actual live prices, spread, slippage, stop-level rules, partial fills, and
broker retcodes can differ from configured distances. Inspect execution records
and MT5 state rather than assuming the configured values were realized.

## Protection modes

`PRE_ATTACH_STOPS` sends the entry with target and stop protection. It is the
default REAL mode in `sn1per.yaml`.

`POST_FILL_STOPS` submits the entry first, waits for a reconciled MT5 position,
then re-reads the authoritative fill and submits protective stops. The current
live adapter restricts this mode to DEMO. If protection fails, it retries
according to the adapter policy and can issue an emergency close; the result is
recorded as rejected/protection failure when protection is not verified.

Neither mode removes the risk of terminal, network, broker, market-gap, or
operator failure. Keep the terminal and account permissions configured for the
intended environment.

## DEMO and REAL behavior

The core does not duplicate Strategy or ML logic for DEMO and REAL. The MT5
adapter reports capabilities, the configuration selects the mode, and the
execution boundary enforces environment-specific operational requirements.
Current model resolution keeps the exploratory V2 authority in DEMO and pins a
protected previous model for REAL when required by the local registry policy.

## Emergency and reconciliation behavior

Before an order, execution checks connection/trading capabilities and existing
positions. After an accepted submission it polls MT5 until the position is
confirmed or reconciliation times out. Protection uses the broker's current
ticket, side, volume, and fill rather than a stale local prediction. Failures
are represented by explicit status, diagnostic code, state history, and timing
fields for later audit.

## Operational limitations

`live-observe` is bounded read-only inference. `live-trade` explicitly submits
orders. `run` coordinates the broader operational path and may start background
learning. No command guarantees profit, a target fill, a stop fill, continuous
connectivity, or protection against all market and infrastructure risks.
