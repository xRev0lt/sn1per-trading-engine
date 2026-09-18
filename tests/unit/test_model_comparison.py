import json
from pathlib import Path

from sn1per.telemetry.model_comparison import read_model_comparison


def _bundle(root: Path, name: str, schema: str = "features-v1") -> None:
    bundle = root / f"sn1per_{name}"
    bundle.mkdir(parents=True)
    (bundle / "metadata.json").write_text(
        json.dumps(
            {
                "model_id": name,
                "maturity": "ACTIVE" if name == "active" else "CANDIDATE",
                "feature_schema_version": schema,
                "label_schema_version": "labels-v0",
                "dataset_schema_version": "dataset-v0",
                "created_at_utc": "2026-01-01T00:00:00+00:00",
                "origin_counts": {"REAL": {"total": 12}},
                "models": {
                    "LONG": {"metrics": {"test": {"roc_auc": 0.7, "brier_score": 0.2}}},
                    "SHORT": {"metrics": {"test": {"roc_auc": 0.6, "brier_score": 0.3}}},
                },
            }
        ),
        encoding="utf-8",
    )


def test_comparison_preserves_lifecycle_and_compatible_metrics(tmp_path) -> None:
    _bundle(tmp_path, "active")
    _bundle(tmp_path, "candidate")
    (tmp_path / "ACTIVE").write_text(str((tmp_path / "sn1per_active").resolve()), encoding="utf-8")
    events = [
        {"event": "REGISTERED", "model_id": "candidate"},
        {
            "event": "ARCHIVED",
            "model_id": "candidate",
            "promotion_reason": "insufficient_net_improvement",
            "evaluation": {
                "active_score": 0.2,
                "candidate_score": 0.21,
                "net_improvement": 0.01,
            },
        },
    ]
    (tmp_path / "lifecycle.jsonl").write_text(
        "\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8"
    )

    result = read_model_comparison(tmp_path, promotion_threshold=0.02)
    assert result.active.model_id == "active"
    assert result.candidate.model_id == "candidate"
    assert result.candidate.training_status == "ARCHIVED"
    assert result.comparison.decision == "ARCHIVED"
    assert result.comparison.evaluation_domains_compatible is True
    assert abs(result.comparison.improvement - 0.01) < 1e-12
    assert result.candidate.metrics["LONG"]["roc_auc"] == 0.7
    assert result.read_latency_ms >= 0


def test_comparison_surfaces_domain_mismatch_and_missing_candidate(tmp_path) -> None:
    _bundle(tmp_path, "active")
    _bundle(tmp_path, "candidate", schema="features-v0")
    (tmp_path / "ACTIVE").write_text(str((tmp_path / "sn1per_active").resolve()), encoding="utf-8")
    (tmp_path / "lifecycle.jsonl").write_text(
        json.dumps({"event": "REGISTERED", "model_id": "candidate"}) + "\n",
        encoding="utf-8",
    )
    mismatch = read_model_comparison(tmp_path)
    assert mismatch.comparison.evaluation_domains_compatible is False
    assert mismatch.comparison.reason == "EVALUATION_DOMAIN_MISMATCH"

    empty = read_model_comparison(tmp_path / "empty")
    assert empty.candidate.model_id is None
    assert empty.comparison.reason == "NO_CANDIDATE"
