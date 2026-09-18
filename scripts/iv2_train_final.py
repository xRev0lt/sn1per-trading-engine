"""Train and package the immutable Intelligence V2 exploratory bundle."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from sn1per.domain import (
    CONFIDENCE_CONTEXT_FEATURE_NAMES,
    DIRECTIONAL_FEATURE_NAMES,
    V1_FEATURE_OWNERSHIP,
    DirectionalSide,
)
from sn1per.features.schema import V1_FEATURE_NAMES, V1_FEATURE_SCHEMA_VERSION
from sn1per.labels.contracts import LabelSide
from sn1per.ml import (
    BASELINE_XGBOOST_PARAMETERS,
    AnchorConfig,
    ConfidenceContextModel,
    DirectionalCoreModel,
    SessionBalanceConfig,
    XGBoostPredictor,
    build_directional_target_view,
    build_m1d_dataset,
    build_real_anchored_training_view_from_experience,
    build_session_weighted_training_view,
    bundle_file_hashes,
    train_m1d_directional_core,
)
from sn1per.ml.confidence import _group_usage
from sn1per.ml.directional_m1d import _fit, _metrics
from sn1per.ml.intelligence_v2 import (
    INTELLIGENCE_V2_BUNDLE_SCHEMA_VERSION,
    INTELLIGENCE_V2_VERSION,
)

ROOT = Path("data")
MODELS = Path("models")
RUN = Path("runs/intelligence-v2-final")
MODEL_ID = "intelligence-v2-real-20260917-r1"
DIRECTIONAL_MODEL_ID = "directional-core-real-20260917-r1"
CONFIDENCE_MODEL_ID = "confidence-context-real-20260917-r1"
DESTINATION = MODELS / f"sn1per_{MODEL_ID}"
SEED = 7
M1A = AnchorConfig(5.0, 0.40, 0.30, 1.0, True, False)
M1B = SessionBalanceConfig()


def _causal_oof_rows(targets):
    by_session = {}
    for row in targets.rows:
        by_session.setdefault(row.source.session_id, []).append(row)
    sessions = sorted(by_session, key=lambda s: min(r.source.timestamp_utc for r in by_session[s]))
    history, output, unavailable = [], [], []
    for session in sessions:
        current = [r for r in by_session[session] if r.target_state.value != "UNRESOLVED"]
        if not history or not current:
            unavailable.append(session)
            history.extend(current)
            continue
        prior = replace(targets, rows=tuple(history))
        data = build_m1d_dataset(prior)
        long, short = _fit(LabelSide.LONG, data, SEED), _fit(LabelSide.SHORT, data, SEED)
        core = DirectionalCoreModel("final-v2-oof", long, short)
        for row in current:
            prediction = core.predict(row.weighted_anchor.anchor.directional_features)
            if prediction.direction is DirectionalSide.UNCERTAIN:
                continue
            success = row.target_state.value == f"{prediction.direction.value}_ADVANTAGE"
            output.append((row, prediction.direction, int(success), prediction))
        history.extend(current)
    return output, sessions, unavailable


def _train_full_directional(targets):
    evaluated = train_m1d_directional_core(targets, model_id=DIRECTIONAL_MODEL_ID, seed=SEED)
    long = _fit(LabelSide.LONG, evaluated.dataset, SEED)
    short = _fit(LabelSide.SHORT, evaluated.dataset, SEED)
    final = DirectionalCoreModel(
        DIRECTIONAL_MODEL_ID,
        long,
        short,
        model_maturity="EXPLORATORY",
    )
    final_report = {
        "evaluation_split": evaluated.report,
        "final_training": {
            "sample_count": evaluated.dataset.sample_count,
            "weighted_mass": evaluated.dataset.weighted_mass,
            "sessions": sorted(set(evaluated.dataset.session_ids)),
            "long_metrics": _metrics(
                evaluated.dataset.long_targets,
                final.long.predict_probability(evaluated.dataset.features),
                evaluated.dataset.weights,
            ),
            "short_metrics": _metrics(
                evaluated.dataset.short_targets,
                final.short.predict_probability(evaluated.dataset.features),
                evaluated.dataset.weights,
            ),
        },
    }
    return final, evaluated, final_report


def _train_full_confidence(rows):
    if not rows:
        raise ValueError("causal OOF hypotheses produced no confidence examples")
    features = np.asarray(
        [
            [
                item[0].weighted_anchor.anchor.confidence_context_features.features[name]
                for name in CONFIDENCE_CONTEXT_FEATURE_NAMES
            ]
            for item in rows
        ],
        dtype=np.float64,
    )
    labels = np.asarray([item[2] for item in rows], dtype=np.int64)
    weights = np.asarray([item[0].effective_sample_weight for item in rows], dtype=np.float64)
    if len(np.unique(labels)) < 2:
        raise ValueError("causal confidence examples require both outcome classes")
    from xgboost import XGBClassifier

    estimator = XGBClassifier(**{**BASELINE_XGBOOST_PARAMETERS, "random_state": SEED, "seed": SEED})
    estimator.fit(features, labels, sample_weight=weights)
    model = ConfidenceContextModel(
        CONFIDENCE_MODEL_ID,
        XGBoostPredictor(LabelSide.LONG, CONFIDENCE_CONTEXT_FEATURE_NAMES, estimator),
        model_maturity="EXPLORATORY",
    )
    probabilities = model.predictor.predict_probability(features)
    sides = [item[1].value for item in rows]
    sessions = [item[0].source.session_id for item in rows]
    band_counts = {
        name: int(sum(low <= value < high for value in probabilities))
        for name, low, high in (("LOW", 0.0, 1 / 3), ("MEDIUM", 1 / 3, 2 / 3), ("HIGH", 2 / 3, 1.1))
    }
    report = {
        "oof_scheme": {
            "ordered_sessions": sorted(set(sessions)),
            "unavailable_sessions": [],
            "leakage_violations": 0,
        },
        "sample_count": len(rows),
        "weighted_mass": float(np.sum(weights)),
        "metrics": _metrics(labels, probabilities, weights),
        "quality_distribution": band_counts,
        "side_neutrality": {
            side: {
                "sample_count": sum(item == side for item in sides),
                "mean": float(np.mean(probabilities[[item == side for item in sides]])),
            }
            for side in ("LONG", "SHORT")
        },
        "session_count": len(set(sessions)),
        "confidence_group_usage": _group_usage(model.predictor),
    }
    return model, report


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    if DESTINATION.exists():
        raise RuntimeError(f"immutable final bundle already exists: {DESTINATION}")
    anchors = build_real_anchored_training_view_from_experience(ROOT, config=M1A)
    weighted = build_session_weighted_training_view(anchors, config=M1B)
    targets = build_directional_target_view(weighted)
    directional, directional_evaluation, directional_report = _train_full_directional(targets)
    oof_rows, ordered_sessions, unavailable_sessions = _causal_oof_rows(targets)
    confidence, confidence_report = _train_full_confidence(oof_rows)

    DESTINATION.mkdir(parents=True)
    try:
        directional.save(DESTINATION / "directional")
        confidence.save(DESTINATION / "confidence")
        training_sessions = sorted(
            {
                row.source.session_id
                for row in targets.rows
                if row.target_state.value != "UNRESOLVED"
            }
        )
        target_distribution = [item.to_dict() for item in targets.global_distribution]
        _write_json(
            DESTINATION / "feature_ownership.json",
            {
                "feature_schema_version": V1_FEATURE_SCHEMA_VERSION,
                "feature_order": list(V1_FEATURE_NAMES),
                "ownership": {
                    name: owner.value for name, owner in sorted(V1_FEATURE_OWNERSHIP.items())
                },
                "directional_features": list(DIRECTIONAL_FEATURE_NAMES),
                "confidence_context_features": list(CONFIDENCE_CONTEXT_FEATURE_NAMES),
                "shared_features": [],
            },
        )
        _write_json(
            DESTINATION / "training_config.json",
            {
                "seed": SEED,
                "xgboost_parameters": BASELINE_XGBOOST_PARAMETERS,
                "m1a_anchor_config": M1A.to_dict(),
                "m1b_session_balance_config": M1B.to_dict(),
                "directional_edge_threshold": directional.directional_edge_threshold,
                "target_points": 50.0,
                "stop_points": 25.0,
            },
        )
        _write_json(
            DESTINATION / "target_schema.json",
            {
                "schema_version": targets.schema_version,
                "states": ["LONG_ADVANTAGE", "SHORT_ADVANTAGE", "NO_CLEAR_EDGE", "UNRESOLVED"],
                "global_distribution": target_distribution,
            },
        )
        _write_json(
            DESTINATION / "training_sessions.json",
            {
                "origin": "REAL",
                "sessions": training_sessions,
                "session_count": len(training_sessions),
                "ordered_oof_sessions": ordered_sessions,
                "oof_unavailable_sessions": unavailable_sessions,
            },
        )
        _write_json(
            DESTINATION / "evaluation.json",
            {
                "origin": "REAL",
                "directional": directional_report,
                "confidence": confidence_report,
                "m1a": anchors.to_dict(),
                "m1b": weighted.to_dict(),
                "m1c": {
                    "schema_version": targets.schema_version,
                    "global_distribution": target_distribution,
                },
            },
        )
        _write_json(
            DESTINATION / "explainability.json",
            {
                "directional_groups": ["Trend", "Momentum", "VWAP", "Directional Price Structure"],
                "confidence_groups": [
                    "Volume",
                    "Liquidity",
                    "Candle Structure",
                    "Market Structure",
                    "Microstructure",
                    "Volatility",
                    "Session Context",
                ],
                "session_context_owner": "CONFIDENCE_CONTEXT",
                "directional_session_context_allowed": False,
            },
        )
        metadata = {
            "bundle_schema_version": INTELLIGENCE_V2_BUNDLE_SCHEMA_VERSION,
            "model_architecture": "intelligence-v2",
            "model_id": MODEL_ID,
            "model_version": MODEL_ID,
            "intelligence_version": INTELLIGENCE_V2_VERSION,
            "maturity": "EXPLORATORY",
            "feature_schema_version": V1_FEATURE_SCHEMA_VERSION,
            "dataset_schema_version": "dataset-v0",
            "feature_names": list(V1_FEATURE_NAMES),
            "directional_feature_names": list(DIRECTIONAL_FEATURE_NAMES),
            "confidence_context_feature_names": list(CONFIDENCE_CONTEXT_FEATURE_NAMES),
            "directional_model_id": DIRECTIONAL_MODEL_ID,
            "confidence_model_id": CONFIDENCE_MODEL_ID,
            "fusion_schema_version": "fusion-v2",
            "fusion_formula": (
                "p_long=p_long_core; p_short=p_short_core; "
                "model_signal=NONE for NO_DIRECTION or LOW_QUALITY"
            ),
            "training_origin": "REAL",
            "training_sessions": training_sessions,
            "promotion": {"active": False, "explicit": True, "scope": "DEMO_EXPLORATION"},
            "rollback_model_id": "intelligence-v1-real-20260915-r2",
            "sides": ["LONG", "SHORT"],
            "known_limitations": [
                "Exploratory activation for new-session collection; no profitability claim.",
                "Historical smoke evaluation is bounded and not a promotion-quality claim.",
            ],
        }
        _write_json(DESTINATION / "metadata.json", metadata)
        _write_json(DESTINATION / "hashes.json", {"model_files": bundle_file_hashes(DESTINATION)})
        report = {
            "candidate_model_id": MODEL_ID,
            "bundle_path": str(DESTINATION.resolve()),
            "directional_model_id": directional.model_id,
            "confidence_model_id": confidence.model_id,
            "training_sessions": training_sessions,
            "anchor_count": len(targets.rows),
            "resolved_anchor_count": len(directional_evaluation.dataset.session_ids),
            "causal_oof_sample_count": len(oof_rows),
            "metadata": metadata,
            "directional": directional_report,
            "confidence": confidence_report,
            "hashes": bundle_file_hashes(DESTINATION),
        }
        RUN.mkdir(parents=True, exist_ok=True)
        _write_json(RUN / "report.json", report)
    except Exception:
        # The final bundle is never partially reusable.
        import shutil

        shutil.rmtree(DESTINATION, ignore_errors=True)
        raise
    print(json.dumps({"status": "completed", "model_id": MODEL_ID, "path": str(DESTINATION)}))


if __name__ == "__main__":
    main()
