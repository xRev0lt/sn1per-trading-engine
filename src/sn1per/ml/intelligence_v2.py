"""Consolidated Intelligence V2 bundle and runtime predictor boundary."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..domain import (
    CONFIDENCE_CONTEXT_FEATURE_NAMES,
    DIRECTIONAL_FEATURE_NAMES,
    FeatureSnapshot,
    FusedPrediction,
    Prediction,
    aggregate_explanation_channel,
    feature_views_from_snapshot,
    fuse_predictions,
)
from ..features.schema import V1_FEATURE_NAMES, V1_FEATURE_SCHEMA_VERSION
from .confidence import ConfidenceContextModel, load_confidence_context_model
from .directional import DirectionalCoreModel, load_directional_core
from .predictor import PredictorLoadError

INTELLIGENCE_V2_BUNDLE_SCHEMA_VERSION = "intelligence-v2-bundle-v1"
INTELLIGENCE_V2_VERSION = "V2"


@dataclass(slots=True)
class IntelligenceV2Model:
    """One predictor composing Directional Core, Context, and V2 Fusion."""

    model_id: str
    directional: DirectionalCoreModel
    confidence: ConfidenceContextModel
    feature_schema_version: str = V1_FEATURE_SCHEMA_VERSION
    model_maturity: str = "EXPLORATORY"
    intelligence_version: str = INTELLIGENCE_V2_VERSION

    @property
    def feature_names(self) -> tuple[str, ...]:
        # The live FeatureEngine still emits one V1 snapshot.  Ownership is
        # enforced when this adapter creates the two restricted branch views.
        return V1_FEATURE_NAMES

    @property
    def directional_model_id(self) -> str:
        return self.directional.model_id

    @property
    def confidence_model_id(self) -> str:
        return self.confidence.model_id

    def predict(self, snapshot: FeatureSnapshot) -> Prediction:
        fused = self._fuse(snapshot)
        return self._prediction(fused)

    def explain(
        self, snapshot: FeatureSnapshot, prediction: Prediction, *, top_n: int = 5
    ) -> tuple[Any, Any]:
        directional, _ = self._branches(snapshot, prediction.prediction_id)
        return self.directional.explain(directional, top_n=top_n)

    def explain_v2(
        self, snapshot: FeatureSnapshot, prediction: Prediction, *, top_n: int = 5
    ) -> dict[str, object]:
        directional, confidence = self._branches(snapshot, prediction.prediction_id)
        directional_prediction = self.directional.predict(directional)
        confidence_prediction = self.confidence.predict(confidence)
        fused = fuse_predictions(directional_prediction, confidence_prediction)
        directional_explanation = self.directional.explain(
            directional, directional_prediction, top_n=top_n
        )
        confidence_explanation = self.confidence.explain(
            confidence, probability=confidence_prediction.confidence, top_n=top_n
        )
        directional_groups = {
            "Trend",
            "Momentum",
            "VWAP",
            "Directional Price Structure",
        }
        return {
            "architecture": "Directional Core -> Confidence Context -> V2 Fusion -> Strategy",
            "intelligence_version": self.intelligence_version,
            "model_id": self.model_id,
            "directional_model_id": self.directional_model_id,
            "confidence_model_id": self.confidence_model_id,
            "directional_side": fused.direction.value,
            "directional_strength": fused.directional_strength,
            "p_long_core": fused.p_long_core,
            "p_short_core": fused.p_short_core,
            "directional_edge": fused.directional_edge,
            "setup_confidence": fused.setup_confidence,
            "opportunity_quality": fused.opportunity_quality,
            "confidence_band": fused.confidence_band.value,
            "opportunity_state": fused.opportunity_state.value,
            "model_signal": fused.model_signal.value,
            "directional_drivers": [
                item.to_dict() for item in fused.directional_prediction.directional_drivers
            ],
            "confidence_drivers": [
                item.to_dict() for item in fused.confidence_reference.confidence_drivers
            ],
            "directional_group_contributions": [
                group.to_dict()
                for channel in directional_explanation
                if channel is not None
                for group in aggregate_explanation_channel(channel)
                if group.semantic_group.value in directional_groups
            ],
            "confidence_group_contributions": [
                item.to_dict() for item in aggregate_explanation_channel(confidence_explanation)
            ],
            "confidence_explanation": confidence_explanation.to_dict(),
            "directional_prediction": directional_prediction.to_dict(),
            "setup_confidence_contract": confidence_prediction.to_dict(),
        }

    def _branches(self, snapshot: FeatureSnapshot, prediction_id: str | None) -> tuple[Any, Any]:
        if snapshot.feature_schema_version != self.feature_schema_version:
            raise PredictorLoadError("V2 feature snapshot schema does not match model bundle")
        return feature_views_from_snapshot(snapshot, prediction_id)

    def _fuse(self, snapshot: FeatureSnapshot) -> FusedPrediction:
        directional, confidence = self._branches(snapshot, None)
        return fuse_predictions(
            self.directional.predict(directional), self.confidence.predict(confidence)
        )

    def _prediction(self, fused: FusedPrediction) -> Prediction:
        return Prediction(
            timestamp_utc=fused.timestamp_utc,
            p_long=fused.p_long,
            p_short=fused.p_short,
            model_id=self.model_id,
            feature_schema_version=self.feature_schema_version,
            prediction_id=fused.prediction_id,
            model_version=self.model_id,
            model_maturity=self.model_maturity,
            intelligence_version=self.intelligence_version,
            directional_model_id=self.directional_model_id,
            confidence_model_id=self.confidence_model_id,
            p_long_core=fused.p_long_core,
            p_short_core=fused.p_short_core,
            setup_confidence=fused.setup_confidence,
            opportunity_quality=fused.opportunity_quality,
            confidence_band=fused.confidence_band.value,
            opportunity_state=fused.opportunity_state.value,
            model_signal=fused.model_signal,
        )


def load_intelligence_v2_bundle(path: str | Path) -> IntelligenceV2Model:
    """Load one immutable consolidated V2 bundle and both branch models."""
    bundle = Path(path)
    try:
        metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        if metadata["bundle_schema_version"] != INTELLIGENCE_V2_BUNDLE_SCHEMA_VERSION:
            raise PredictorLoadError("unsupported Intelligence V2 bundle schema")
        if metadata["feature_schema_version"] != V1_FEATURE_SCHEMA_VERSION:
            raise PredictorLoadError("Intelligence V2 requires features-v1")
        if tuple(metadata["feature_names"]) != V1_FEATURE_NAMES:
            raise PredictorLoadError("Intelligence V2 feature order is incompatible")
        if tuple(metadata["directional_feature_names"]) != DIRECTIONAL_FEATURE_NAMES:
            raise PredictorLoadError("directional feature ownership is incompatible")
        if tuple(metadata["confidence_context_feature_names"]) != CONFIDENCE_CONTEXT_FEATURE_NAMES:
            raise PredictorLoadError("confidence feature ownership is incompatible")
        directional = load_directional_core(bundle / "directional")
        confidence = load_confidence_context_model(bundle / "confidence")
        model_id = str(metadata["model_id"])
        if metadata["directional_model_id"] != directional.model_id:
            raise PredictorLoadError("directional component identity does not match manifest")
        if metadata["confidence_model_id"] != confidence.model_id:
            raise PredictorLoadError("confidence component identity does not match manifest")
        return IntelligenceV2Model(
            model_id=model_id,
            directional=directional,
            confidence=confidence,
            model_maturity=str(metadata.get("maturity", "EXPLORATORY")),
            intelligence_version=str(metadata.get("intelligence_version", INTELLIGENCE_V2_VERSION)),
        )
    except PredictorLoadError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise PredictorLoadError(f"could not load Intelligence V2 bundle: {bundle}") from exc


def bundle_file_hashes(path: str | Path) -> dict[str, str]:
    """Return deterministic SHA-256 hashes for model files in a bundle."""
    root = Path(path)
    files = sorted(
        item for item in root.rglob("*") if item.is_file() and item.name.endswith(".ubj")
    )
    return {
        item.relative_to(root).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in files
    }
