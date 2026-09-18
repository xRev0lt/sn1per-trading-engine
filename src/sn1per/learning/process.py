"""Process boundary for candidate learning so live inference remains independent."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..config import Config
from ..experience import ExperienceStore
from ..features.schema import FEATURE_SCHEMA_VERSION
from ..ml.lifecycle import real_retraining_due
from .loop import MaturationResult, mature


@dataclass(slots=True)
class LearningProcess:
    process: mp.Process
    result_queue: Any

    def is_alive(self) -> bool:
        return self.process.is_alive()

    def join(self, timeout: float | None = None) -> None:
        self.process.join(timeout)

    def shutdown(self, timeout: float = 2.0) -> None:
        """Allow the worker to finish, then stop it without touching live state."""
        self.process.join(timeout)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout)

    def result(self, timeout: float | None = None) -> MaturationResult:
        try:
            payload = self.result_queue.get(timeout=timeout)
        except Exception as exc:
            raise RuntimeError("learning process produced no result") from exc
        if payload[0] == "error":
            raise RuntimeError(payload[1])
        return payload[1]


def _worker(queue: Any, kwargs: dict[str, Any]) -> None:
    try:
        kwargs["experience_stores"] = tuple(
            ExperienceStore(root, session_id=session_id, origin=origin)
            for root, session_id, origin in kwargs.pop("experience_sources")
        )
        queue.put(("ok", mature(**kwargs)))
    except BaseException as exc:
        queue.put(("error", f"candidate learning failed: {exc}"))


def start_learning_process(
    sessions: Iterable[str | Path],
    *,
    baseline_model: str | Path,
    model_root: str | Path = "models",
    report_root: str | Path = "runs",
    candidate_id: str,
    config: Config,
    seed: int = 7,
    experience_stores: Iterable[ExperienceStore] = (),
    real_examples_since_previous_activation: int | None = None,
    feature_schema_version: str = FEATURE_SCHEMA_VERSION,
) -> LearningProcess:
    """Start one isolated candidate cycle; the caller may continue live inference."""
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_worker,
        args=(queue, {"sessions": tuple(sessions), "baseline_model": baseline_model,
                      "model_root": model_root, "report_root": report_root,
                      "candidate_id": candidate_id, "config": config, "seed": seed,
                      # Transfer durable identity, never thread-local buffers or caches.
                      "experience_sources": tuple(
                          (store.root.parent.resolve(), store.session_id, store.origin)
                          for store in experience_stores
                      ),
                      "real_examples_since_previous_activation": (
                          real_examples_since_previous_activation
                      ), "feature_schema_version": feature_schema_version}),
        daemon=True,
    )
    try:
        process.start()
    except BaseException:
        queue.close()
        raise
    return LearningProcess(process, queue)


def start_learning_if_due(
    sessions: Iterable[str | Path],
    *,
    experience_stores: Iterable[ExperienceStore],
    since: Any | None,
    baseline_model: str | Path,
    model_root: str | Path = "models",
    report_root: str | Path = "runs",
    candidate_id: str,
    config: Config,
    seed: int = 7,
    real_examples_since_previous_activation: int | None = None,
    feature_schema_version: str = FEATURE_SCHEMA_VERSION,
) -> LearningProcess | None:
    """Start learning only after the configured count of new finalized REAL labels."""
    stores = tuple(experience_stores)
    real_examples = (
        real_examples_since_previous_activation
        if real_examples_since_previous_activation is not None
        else sum(store.finalized_real_count(since) for store in stores)
    )
    if not real_retraining_due(real_examples, config.learning.minimum_real_experience):
        return None
    return start_learning_process(
        sessions,
        baseline_model=baseline_model,
        model_root=model_root,
        report_root=report_root,
        candidate_id=candidate_id,
        config=config,
        seed=seed,
        experience_stores=stores,
        real_examples_since_previous_activation=real_examples,
        feature_schema_version=feature_schema_version,
    )
