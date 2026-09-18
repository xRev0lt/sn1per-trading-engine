---
name: sn1per-replay
description: Build or validate Sn1per historical replay so it uses the live core pipeline, preserves causality, remains deterministic, and can rediscover opportunities with newer models.
---

# Replay contract

- Replay source emits the same domain `MarketEvent` contract consumed by live market input.
- Core feature/prediction/strategy code must not branch on "replay" versus "live" unless behavior truly belongs to the source/clock/execution adapter.
- Use an abstract clock/time source where runtime time matters.
- Preserve original chronological ordering and timestamp precision supported by the source.
- No future event may influence features or decisions at the current event.
- Historical raw data is the authoritative input; stored opportunity lists are not authoritative.
- Re-running a session with a newer model must be able to discover different opportunities.
- MAX-speed replay must not sleep to mimic wall-clock time.
- Same inputs + same config + same model version must yield the same deterministic replay outputs, except explicitly documented nondeterministic components.
- Replaying one session repeatedly must not increase unique-session experience.
