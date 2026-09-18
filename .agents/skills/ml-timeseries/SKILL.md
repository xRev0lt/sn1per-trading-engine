---
name: sn1per-ml-timeseries
description: Implement or review Sn1per XGBoost training, feature generation, labels, evaluation, model registry, and market time-series ML without leakage.
---

# ML and time-series rules

- Features available at timestamp T may use only information available at or before T.
- Future path inspection belongs only in offline labeling/evaluation.
- Preserve event chronology.
- Use temporal or walk-forward validation; never random-split market observations as the primary performance estimate.
- Keep training/evaluation sessions identifiable so repeated replay of one session does not inflate independent experience.
- Record feature schema, training window/session IDs, model parameters, metrics, and model version metadata.
- XGBoost is accessed behind the predictor/model contract.
- Prefer deterministic seeds and reproducible dataset construction.
- Evaluate probability quality and trading utility, not accuracy alone.
- At minimum inspect win rate, expectancy, profit factor/drawdown where meaningful, probability calibration, and performance by session/context.
- Do not promote a new model merely because in-sample metrics improved.
- Keep live model artifacts immutable during a running inference session.
