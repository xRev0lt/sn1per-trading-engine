---
name: sn1per-architecture
description: Apply Sn1per architectural boundaries when adding or changing modules, dependencies, adapters, domain contracts, live/replay flows, or execution logic.
---

# Architecture guardrails

Use the technical source of truth as authoritative.

Required properties:
- Local-first modular monolith.
- One core market-to-decision pipeline shared by LIVE and REPLAY.
- Domain/core independent from MT5, broker/account type, concrete ML library, and storage implementation.
- External systems integrated through narrow adapters/contracts.
- Prefer composition and plain modules over new engines/services/framework layers.
- Do not create DEMO versus REAL execution branches as product logic.
- Runtime capability discovery may validate whether the connected environment can perform the requested operation.
- MT5 remains authoritative for actual positions/orders in live execution.
- Strategy converts predictions/context into a decision; it must not become a duplicate ML system made from dozens of hidden rules.
- Risk remains small and explicit unless the source of truth is intentionally revised.
- New abstractions require a present, demonstrated need.

When a requested change would violate a source-of-truth decision, do not silently work around it. Implement the nearest compliant solution or report the exact conflict.
