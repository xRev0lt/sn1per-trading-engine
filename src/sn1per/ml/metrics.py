"""Probability and classification metrics for offline model evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def evaluate_predictions(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Evaluate probabilities without inventing classification metrics for one-class data."""
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.shape[0] != probabilities.shape[0] or targets.shape[0] == 0:
        raise ValueError("targets and probabilities must have the same non-zero length")
    probabilities = np.clip(probabilities, 1e-15, 1 - 1e-15)
    class_counts = {"0": int(np.sum(targets == 0)), "1": int(np.sum(targets == 1))}
    both_classes = len(np.unique(targets)) == 2
    observed_rate = float(np.mean(targets))
    predicted_rate = float(np.mean(probabilities))
    metrics: dict[str, Any] = {
        "sample_count": int(targets.shape[0]),
        "class_counts": class_counts,
        "roc_auc": float(roc_auc_score(targets, probabilities)) if both_classes else None,
        "pr_auc": float(average_precision_score(targets, probabilities)) if both_classes else None,
        "log_loss": float(log_loss(targets, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(targets, probabilities)),
        "calibration": {
            "observed_positive_rate": observed_rate,
            "mean_predicted_probability": predicted_rate,
            "absolute_rate_gap": abs(predicted_rate - observed_rate),
        },
    }
    return metrics
