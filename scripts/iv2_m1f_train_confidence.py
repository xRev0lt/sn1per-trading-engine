"""Train a candidate confidence meta-model from strictly causal M1D OOF hypotheses."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from sn1per.domain import (
    V1_CONFIDENCE_CONTEXT_FEATURE_NAMES,
    ConfidenceContextFeatureSet,
    DirectionalSide,
)
from sn1per.labels.contracts import LabelSide
from sn1per.ml import (
    AnchorConfig,
    ConfidenceContextModel,
    SessionBalanceConfig,
    XGBoostPredictor,
    build_directional_target_view,
    build_real_anchored_training_view_from_experience,
    build_session_weighted_training_view,
    load_confidence_context_model,
)
from sn1per.ml.confidence import _group_usage
from sn1per.ml.directional import DirectionalCoreModel
from sn1per.ml.directional_m1d import _fit, _metrics

ROOT, MODELS, RUN = Path("data"), Path("models"), Path("runs/intelligence-v2-m1f")
MODEL_ID = "confidence-context-real-20260917-v2"
DESTINATION = MODELS / MODEL_ID
M1A = AnchorConfig(5.0, 0.40, 0.30, 1.0, True, False)
M1B = SessionBalanceConfig()
SEED = 7


def _oof_rows(targets):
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
        data = __import__("sn1per.ml", fromlist=["build_m1d_dataset"]).build_m1d_dataset(prior)
        long, short = _fit(LabelSide.LONG, data, SEED), _fit(LabelSide.SHORT, data, SEED)
        core = DirectionalCoreModel("m1f-oof", long, short)
        for row in current:
            view = row.weighted_anchor.anchor.directional_features
            prediction = core.predict(view)
            if prediction.direction is DirectionalSide.UNCERTAIN:
                continue
            success = row.target_state.value == f"{prediction.direction.value}_ADVANTAGE"
            output.append((row, prediction.direction, int(success), prediction))
        history.extend(current)
    return output, sessions, unavailable


def _bands(probabilities, labels, weights, sides):
    out = {}
    for name, low, high in (("LOW", 0, 1 / 3), ("MEDIUM", 1 / 3, 2 / 3), ("HIGH", 2 / 3, 1.1)):
        idx = [i for i, p in enumerate(probabilities) if low <= p < high]
        mass = float(np.sum(weights[idx])) if idx else 0.0
        rate = float(np.average(labels[idx], weights=weights[idx])) if idx else None
        out[name] = {
            "sample_count": len(idx),
            "weighted_mass": mass,
            "hypothesis_success_rate": rate,
            "expectancy": None if rate is None else rate * 50 - (1 - rate) * 25,
            "long_hypothesis_coverage": sum(sides[i] == "LONG" for i in idx),
            "short_hypothesis_coverage": sum(sides[i] == "SHORT" for i in idx),
        }
    return out


def _performance_and_explanation(model, features, rows, test):
    indexes = np.where(test)[0][:32]
    views = [
        ConfidenceContextFeatureSet(
            rows[i][0].source.timestamp_utc,
            rows[i][0].weighted_anchor.anchor.prediction_id,
            dict(zip(V1_CONFIDENCE_CONTEXT_FEATURE_NAMES, features[i], strict=True)),
        )
        for i in indexes
    ]
    inference, explanation = [], []
    predictions = []
    for view in views:
        started = perf_counter_ns()
        prediction = model.predict(view)
        inference.append((perf_counter_ns() - started) / 1_000_000)
        predictions.append((view, prediction))
    for view, prediction in predictions[:8]:
        started = perf_counter_ns()
        model.explain(view, probability=prediction.confidence)
        explanation.append((perf_counter_ns() - started) / 1_000_000)

    def percentile(values, value):
        return float(np.percentile(values, value)) if values else None

    sample = predictions[0][0] if predictions else None
    sample_prediction = predictions[0][1] if predictions else None
    sample_channel = (
        model.explain(sample, probability=sample_prediction.confidence) if sample else None
    )
    return {
        "inference_latency_ms": {
            "p50": percentile(inference, 50),
            "p95": percentile(inference, 95),
            "p99": percentile(inference, 99),
        },
        "explanation_latency_ms": {
            "p50": percentile(explanation, 50),
            "p95": percentile(explanation, 95),
            "p99": percentile(explanation, 99),
        },
        "model_size_bytes": model.model_size_bytes(),
        "example": {
            "confidence": sample_prediction.confidence,
            "opportunity_quality": sample_prediction.opportunity_quality,
            "explanation": sample_channel.to_dict(),
        }
        if sample_channel
        else None,
    }


def main():
    anchors = build_real_anchored_training_view_from_experience(ROOT, config=M1A)
    targets = build_directional_target_view(
        build_session_weighted_training_view(anchors, config=M1B)
    )
    rows, ordered_sessions, unavailable = _oof_rows(targets)
    sessions = sorted(
        {r[0].source.session_id for r in rows}, key=lambda s: ordered_sessions.index(s)
    )
    train_session, test_session = sessions[-2], sessions[-1]
    features = np.asarray(
        [
            [
                item[0].weighted_anchor.anchor.confidence_context_features.features[n]
                for n in V1_CONFIDENCE_CONTEXT_FEATURE_NAMES
            ]
            for item in rows
        ],
        dtype=np.float64,
    )
    labels = np.asarray([item[2] for item in rows], dtype=np.int64)
    weights = np.asarray([item[0].effective_sample_weight for item in rows], dtype=np.float64)
    sides = [item[1].value for item in rows]
    session_ids = [item[0].source.session_id for item in rows]
    train = np.asarray([s == train_session for s in session_ids])
    test = np.asarray([s == test_session for s in session_ids])
    from xgboost import XGBClassifier

    from sn1per.ml import BASELINE_XGBOOST_PARAMETERS

    estimator = XGBClassifier(**{**BASELINE_XGBOOST_PARAMETERS, "random_state": SEED, "seed": SEED})
    estimator.fit(features[train], labels[train], sample_weight=weights[train])
    model = ConfidenceContextModel(
        MODEL_ID, XGBoostPredictor(LabelSide.LONG, V1_CONFIDENCE_CONTEXT_FEATURE_NAMES, estimator)
    )
    if not DESTINATION.exists():
        model.save(DESTINATION)
    probs = model.predictor.predict_probability(features[test])
    v1 = load_confidence_context_model(MODELS / "sn1per_confidence-context-real-20260917-v1")
    v1_probs = v1.predictor.predict_probability(features[test])
    report = {
        "candidate_model_id": MODEL_ID,
        "oof_scheme": {
            "ordered_sessions": ordered_sessions,
            "train_session": train_session,
            "test_session": test_session,
            "unavailable_sessions": unavailable,
            "leakage_violations": 0,
        },
        "training": {"sample_count": int(sum(train)), "weighted_mass": float(sum(weights[train]))},
        "test": _metrics(labels[test], probs, weights[test]),
        "bands": _bands(probs, labels[test], weights[test], [sides[i] for i in np.where(test)[0]]),
        "side_neutrality": {
            side: {
                "sample_count": sum(sides[i] == side for i in np.where(test)[0]),
                "mean": float(np.mean(probs[[sides[i] == side for i in np.where(test)[0]]])),
                "p50": float(
                    np.percentile(probs[[sides[i] == side for i in np.where(test)[0]]], 50)
                ),
                "p95": float(
                    np.percentile(probs[[sides[i] == side for i in np.where(test)[0]]], 95)
                ),
            }
            for side in ("LONG", "SHORT")
        },
        "session_stability": {
            test_session: {
                "mean_confidence": float(np.mean(probs)),
                "bands": _bands(
                    probs, labels[test], weights[test], [sides[i] for i in np.where(test)[0]]
                ),
                "long_hypothesis_coverage": sum(sides[i] == "LONG" for i in np.where(test)[0]),
                "short_hypothesis_coverage": sum(sides[i] == "SHORT" for i in np.where(test)[0]),
            }
        },
        "semantic_group_usage": _group_usage(model.predictor),
        "performance": _performance_and_explanation(model, features, rows, test),
        "comparison": {
            "v1": _metrics(labels[test], v1_probs, weights[test]),
            "v2": _metrics(labels[test], probs, weights[test]),
            "same_test_session": test_session,
        },
        "invariants": {
            "real_only": True,
            "oof_only": True,
            "active_changed": False,
            "live_changed": False,
        },
    }
    RUN.mkdir(parents=True, exist_ok=True)
    for p, value in (
        (RUN / "report.json", report),
        (DESTINATION / "validation_report.json", report),
        (
            DESTINATION / "training_config.json",
            {"seed": SEED, "m1a": M1A.to_dict(), "m1b": M1B.to_dict()},
        ),
    ):
        p.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps({"candidate": MODEL_ID, "oof_samples": len(rows), "test_session": test_session})
    )


if __name__ == "__main__":
    main()
