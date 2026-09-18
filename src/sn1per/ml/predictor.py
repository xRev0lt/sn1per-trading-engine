"""XGBoost predictor implementation behind the ML boundary."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..domain import (
    ExplanationChannel,
    ExplanationContribution,
    FeatureSnapshot,
    Prediction,
    explanation_feature_group,
)
from ..features.schema import FEATURE_SCHEMA_VERSION, feature_schema
from ..labels.contracts import LabelSide
from .dataset import BinaryDataset, TemporalSplit
from .metrics import evaluate_predictions


class Predictor(Protocol):
    """Minimal probability predictor contract."""

    def predict_probability(self, features: np.ndarray) -> np.ndarray: ...

    def predict(self, snapshot: FeatureSnapshot) -> Prediction: ...


BASELINE_XGBOOST_PARAMETERS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 50,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 1,
    "verbosity": 0,
}


class InsufficientTrainingDataError(ValueError):
    """Raised when a side lacks the two classes required for baseline training."""


class PredictorLoadError(ValueError):
    """Raised when a versioned local model bundle is invalid or unavailable."""


class ContributionUnavailableError(ValueError):
    """Raised internally when a model cannot provide valid local contributions."""


@dataclass(slots=True)
class XGBoostPredictor:
    side: LabelSide
    feature_names: tuple[str, ...]
    estimator: Any

    def predict_probability(self, features: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict_proba(features)[:, 1], dtype=np.float64)

    def explain(
        self,
        features: np.ndarray,
        *,
        reported_probability: float,
        top_n: int = 5,
    ) -> ExplanationChannel:
        """Build a local SHAP-style margin explanation from this booster only."""
        try:
            import xgboost as xgb

            vector = np.asarray(features, dtype=np.float64)
            matrix = xgb.DMatrix(vector, feature_names=list(self.feature_names), nthread=1)
            booster = self.estimator.get_booster()
            contribution_rows = np.asarray(booster.predict(matrix, pred_contribs=True))
            margin_values = np.asarray(booster.predict(matrix, output_margin=True))
        except Exception as exc:
            raise ContributionUnavailableError(
                "model backend cannot provide contributions"
            ) from exc
        if contribution_rows.ndim != 2 or contribution_rows.shape != (
            1,
            len(self.feature_names) + 1,
        ):
            raise ContributionUnavailableError("model contribution shape does not match schema")
        if margin_values.size != 1:
            raise ContributionUnavailableError("model margin shape is not scalar")
        row = contribution_rows[0].astype(np.float64, copy=False)
        raw_margin = float(np.asarray(margin_values).reshape(-1)[0])
        if not np.isfinite(row).all() or not math.isfinite(raw_margin):
            raise ContributionUnavailableError("model contributions are not finite")
        base = float(row[-1])
        values = row[:-1]
        reconstructed = base + float(values.sum())
        if not np.isclose(reconstructed, raw_margin, rtol=1e-5, atol=1e-6):
            raise ContributionUnavailableError("model contribution margin reconstruction failed")
        probability = _sigmoid(raw_margin)
        if not math.isclose(probability, reported_probability, rel_tol=1e-5, abs_tol=1e-6):
            raise ContributionUnavailableError(
                "model contribution probability reconstruction failed"
            )
        contributions = tuple(
            ExplanationContribution(
                feature_name=name,
                contribution=float(value),
                magnitude=abs(float(value)),
                semantic_group=explanation_feature_group(name),
            )
            for name, value in zip(self.feature_names, values, strict=True)
        )
        positive = tuple(
            sorted(
                (
                    item
                    for item in contributions
                    if item.contribution is not None and item.contribution > 0
                ),
                key=lambda item: (-float(item.magnitude), item.feature_name),
            )[:top_n]
        )
        negative = tuple(
            sorted(
                (
                    item
                    for item in contributions
                    if item.contribution is not None and item.contribution < 0
                ),
                key=lambda item: (-float(item.magnitude), item.feature_name),
            )[:top_n]
        )
        return ExplanationChannel(
            base_contribution=base,
            contributions=contributions,
            top_positive_drivers=positive,
            top_negative_drivers=negative,
            contribution_space="log_odds",
            raw_margin=raw_margin,
            reconstructed_raw_margin=reconstructed,
            probability=probability,
        )


@dataclass(slots=True)
class LoadedModel:
    """Two-side local model bundle exposed through the predictor boundary."""

    model_id: str
    feature_names: tuple[str, ...]
    long: XGBoostPredictor
    short: XGBoostPredictor
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    model_maturity: str | None = None

    def _vector(self, snapshot: FeatureSnapshot) -> np.ndarray:
        if snapshot.feature_schema_version != self.feature_schema_version:
            raise PredictorLoadError("feature snapshot schema does not match model bundle")
        if snapshot.timestamp_utc.tzinfo is None:
            raise PredictorLoadError("prediction timestamps must be timezone-aware")
        try:
            vector = np.asarray(
                [[float(snapshot.numeric_features[name]) for name in self.feature_names]],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PredictorLoadError("feature snapshot is missing model features") from exc
        if not np.isfinite(vector).all():
            raise PredictorLoadError("model features must be finite")
        return vector

    def predict(self, snapshot: FeatureSnapshot) -> Prediction:
        vector = self._vector(snapshot)
        p_long = float(self.long.predict_probability(vector)[0])
        p_short = float(self.short.predict_probability(vector)[0])
        return Prediction(
            timestamp_utc=snapshot.timestamp_utc.astimezone(timezone.utc),
            p_long=p_long,
            p_short=p_short,
            model_id=self.model_id,
            feature_schema_version=snapshot.feature_schema_version,
            model_version=self.model_id,
            model_maturity=self.model_maturity,
        )

    def explain(
        self, snapshot: FeatureSnapshot, prediction: Prediction, *, top_n: int = 5
    ) -> tuple[ExplanationChannel | None, ExplanationChannel | None]:
        """Explain LONG and SHORT independently; unsupported sides fail soft."""
        vector = self._vector(snapshot)
        channels: list[ExplanationChannel | None] = []
        for model, probability in (
            (self.long, prediction.p_long),
            (self.short, prediction.p_short),
        ):
            try:
                channels.append(
                    model.explain(vector, reported_probability=probability, top_n=top_n)
                )
            except ContributionUnavailableError:
                channels.append(None)
        return channels[0], channels[1]


def _sigmoid(margin: float) -> float:
    if margin >= 0:
        return 1.0 / (1.0 + math.exp(-margin))
    exp_margin = math.exp(margin)
    return exp_margin / (1.0 + exp_margin)


def load_model_bundle(path: str | Path) -> LoadedModel:
    """Load an immutable local registry bundle without contacting MT5 or a service."""
    bundle = Path(path)
    metadata_path = bundle / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model_architecture") == "intelligence-v2":
            from .intelligence_v2 import load_intelligence_v2_bundle

            return load_intelligence_v2_bundle(bundle)  # type: ignore[return-value]
        model_id = str(metadata["model_id"])
        feature_names = tuple(str(name) for name in metadata["feature_names"])
        schema = feature_schema(metadata["feature_schema_version"])
        if feature_names != schema.names:
            raise PredictorLoadError("model feature names do not match feature schema")
        if not feature_names:
            raise PredictorLoadError("model bundle has no feature names")
        from xgboost import XGBClassifier

        # Single-row inference must not wake an OpenMP team for every tick.
        # This controls local computation only; model trees/probabilities are unchanged.
        long_estimator = XGBClassifier(n_jobs=1)
        short_estimator = XGBClassifier(n_jobs=1)
        long_estimator.load_model(bundle / "long.ubj")
        short_estimator.load_model(bundle / "short.ubj")
    except PredictorLoadError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, ImportError) as exc:
        raise PredictorLoadError(f"could not load model bundle: {bundle}") from exc
    return LoadedModel(
        model_id=model_id,
        feature_names=feature_names,
        long=XGBoostPredictor(LabelSide.LONG, feature_names, long_estimator),
        short=XGBoostPredictor(LabelSide.SHORT, feature_names, short_estimator),
        feature_schema_version=str(metadata["feature_schema_version"]),
        model_maturity=str(metadata["maturity"]) if metadata.get("maturity") is not None else None,
    )


@dataclass(frozen=True, slots=True)
class TrainedModel:
    side: LabelSide
    predictor: XGBoostPredictor
    seed: int
    parameters: dict[str, Any]
    metrics: dict[str, dict[str, Any]]
    sample_counts: dict[str, int]
    class_counts: dict[str, dict[int, int]]


def train_baseline(
    dataset: BinaryDataset,
    split: TemporalSplit,
    *,
    seed: int = 7,
    sample_weight_by_origin: dict[str, float] | None = None,
) -> TrainedModel:
    """Train one independent deterministic XGBoost binary classifier."""
    if len(np.unique(split.train.targets)) < 2:
        raise InsufficientTrainingDataError(
            f"{dataset.side.value} training data must contain both TP and SL classes"
        )
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise InsufficientTrainingDataError("xgboost is not installed") from exc

    parameters = {**BASELINE_XGBOOST_PARAMETERS, "random_state": seed, "seed": seed}
    estimator = XGBClassifier(**parameters)
    weights = None
    if sample_weight_by_origin is not None:
        if not split.train.origins:
            raise InsufficientTrainingDataError("origin metadata is required for sample weighting")
        weights = np.asarray(
            [sample_weight_by_origin.get(origin, 1.0) for origin in split.train.origins],
            dtype=np.float64,
        )
        if np.any(~np.isfinite(weights)) or np.any(weights <= 0):
            raise InsufficientTrainingDataError("origin sample weights must be finite and positive")
    estimator.fit(split.train.features, split.train.targets, sample_weight=weights)
    predictor = XGBoostPredictor(dataset.side, dataset.feature_names, estimator)
    metrics = {
        "train": evaluate_predictions(
            split.train.targets, predictor.predict_probability(split.train.features)
        ),
        "validation": evaluate_predictions(
            split.validation.targets, predictor.predict_probability(split.validation.features)
        ),
        "test": evaluate_predictions(
            split.test.targets, predictor.predict_probability(split.test.features)
        ),
    }
    return TrainedModel(
        side=dataset.side,
        predictor=predictor,
        seed=seed,
        parameters=parameters,
        metrics=metrics,
        sample_counts={
            "total": dataset.sample_count,
            "train": split.train.sample_count,
            "validation": split.validation.sample_count,
            "test": split.test.sample_count,
        },
        class_counts={
            "total": dataset.class_counts,
            "train": split.train.class_counts,
            "validation": split.validation.class_counts,
            "test": split.test.class_counts,
        },
    )
