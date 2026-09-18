---
name: sn1per-mt5
description: Implement or review Sn1per MetaTrader 5 market-data and execution integration while keeping account type and broker details out of core business logic.
---

# MT5 adapter rules

- Keep MetaTrader5 API calls inside the MT5 adapter/integration boundary.
- Discover the connected account/terminal and instrument capabilities at runtime.
- Do not hardcode login, account number, server, DEMO/REAL status, broker-specific credentials, or local terminal paths into core logic.
- Do not create different strategy/ML behavior for DEMO versus REAL.
- Resolve instrument/contract details through adapter configuration/discovery; avoid making a specific WIN contract code the identity of the ML domain.
- Normalize broker/terminal properties such as tick size, digits, minimum volume, filling mode, trading permission, and symbol availability inside the integration boundary.
- Query MT5 for authoritative real position/order state when reconciliation is needed.
- Fail only on concrete inability/safety conditions such as no connection, non-tradable instrument, invalid order parameters, or denied trading capability—not because an environment lacks an internal approval label.
- Never persist or log sensitive account information unless strictly necessary; redact identifiers in diagnostics.
