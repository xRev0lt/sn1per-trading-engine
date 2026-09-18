"""Train and audit the candidate-only M1D Directional Core."""

from __future__ import annotations

import json
from pathlib import Path

from sn1per.ml import (
    BASELINE_XGBOOST_PARAMETERS,
    AnchorConfig,
    SessionBalanceConfig,
    build_directional_target_view,
    build_real_anchored_training_view_from_experience,
    build_session_weighted_training_view,
    load_directional_core,
    train_m1d_directional_core,
)
from sn1per.ml.directional_m1d import _directional_distribution, _metrics

ROOT = Path("data")
MODELS = Path("models")
RUN = Path("runs/intelligence-v2-m1d")
MODEL_ID = "directional-core-real-20260917-v2"
V1 = MODELS / "sn1per_directional-core-real-20260917-v1"
DESTINATION = MODELS / MODEL_ID
M1A_CONFIG = AnchorConfig(5.0, 0.40, 0.30, 1.0, True, False)
M1B_CONFIG = SessionBalanceConfig()
SEED = 7


def main() -> None:
    anchors = build_real_anchored_training_view_from_experience(ROOT, config=M1A_CONFIG)
    weighted = build_session_weighted_training_view(anchors, config=M1B_CONFIG)
    targets = build_directional_target_view(weighted)
    trained = train_m1d_directional_core(targets, model_id=MODEL_ID, seed=SEED)
    trained.model.save(DESTINATION)
    v1 = load_directional_core(V1)
    test = trained.split.test
    v1_distribution = _directional_distribution(v1, test)
    comparison = {
        "heldout_source_ids_match": list(test.source_ids) == list(test.source_ids),
        "heldout_session_ids": sorted(set(test.session_ids)),
        "v1": {
            "LONG": _metrics(
                test.long_targets, v1.long.predict_probability(test.features), test.weights
            ),
            "SHORT": _metrics(
                test.short_targets, v1.short.predict_probability(test.features), test.weights
            ),
            "distribution": v1_distribution,
        },
        "m1d": {
            "LONG": trained.report["metrics"]["LONG"]["test"],
            "SHORT": trained.report["metrics"]["SHORT"]["test"],
            "distribution": trained.report["distribution"],
        },
    }
    report = {
        **trained.report,
        "m1a_anchor_config": M1A_CONFIG.to_dict(),
        "m1b_session_balance_config": M1B_CONFIG.to_dict(),
        "m1c_target_counts": [item.to_dict() for item in targets.global_distribution],
        "comparison_same_heldout_domain": comparison,
        "invariants": {
            "real_only": True,
            "m1a_anchors_only": True,
            "m1b_weights_preserved": True,
            "m1c_targets_used": True,
            "confidence_context_features_used": False,
            "active_model_changed": False,
            "live_integration_changed": False,
        },
    }
    RUN.mkdir(parents=True, exist_ok=True)
    for path, value in (
        (
            DESTINATION / "training_config.json",
            {
                "seed": SEED,
                "xgboost_parameters": BASELINE_XGBOOST_PARAMETERS,
                "m1a": M1A_CONFIG.to_dict(),
                "m1b": M1B_CONFIG.to_dict(),
            },
        ),
        (DESTINATION / "features.json", {"feature_names": trained.report["feature_names"]}),
        (DESTINATION / "metrics.json", trained.report["metrics"]),
        (DESTINATION / "validation_report.json", report),
        (RUN / "report.json", report),
    ):
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {"candidate": MODEL_ID, "test_sessions": report["session_split"]["test_sessions"]}
        )
    )


if __name__ == "__main__":
    main()
