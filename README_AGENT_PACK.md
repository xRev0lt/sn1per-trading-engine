# Sn1per Codex Autonomy Pack

Drop these files at the Git repository root.

Contents:
- `AGENTS.md`: repository-wide operating contract.
- `.agents/skills/goal-execution/`: autonomous bounded GOAL workflow.
- `.agents/skills/repo-hygiene/`: Git/secrets/artifact hygiene.
- `.agents/skills/architecture/`: Sn1per architectural boundaries.
- `.agents/skills/ml-timeseries/`: XGBoost/time-series ML rules.
- `.agents/skills/replay/`: deterministic causal replay rules.
- `.agents/skills/mt5/`: agnostic MT5 integration rules.
- `.agents/skills/testing/`: proportional quality gates.

The pack intentionally does not include generated scripts, config files, hooks, plugins, or dependencies.
Add them only when a concrete implementation GOAL proves they are necessary.
