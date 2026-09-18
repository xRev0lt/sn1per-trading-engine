# sn1per-trading-engine
SN1PER is an open-source, event-driven algorithmic trading and machine-learning engine focused on deterministic decision-making, risk management and execution.
## Operations Cockpit

Launch the local read-only Streamlit dashboard with:

```text
sn1per cockpit
```

It reads the runtime status bridge and bounded recent telemetry. It does not
connect to MT5, submit orders, mutate models, or trigger learning.
