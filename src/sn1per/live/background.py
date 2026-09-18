"""Bounded in-process lanes for durable evidence and supersedable observability."""

from __future__ import annotations

import logging
from collections import deque
from contextlib import nullcontext
from threading import Condition, Thread
from time import perf_counter_ns
from typing import Any, Callable

_LOGGER = logging.getLogger(__name__)


class BackgroundFailure(RuntimeError):
    """Authoritative evidence could not be drained; further execution must stop."""


class BackgroundLane:
    """One ordered worker, with explicit preservation or latest-only backpressure.

    Preserved work waits only at capacity, never drops, and exposes write failures.
    Coalescible work replaces the pending task (never the running task). Its failures
    are logged and isolated. Producers pass immutable values or owned snapshots.
    """

    def __init__(
        self,
        name: str,
        *,
        capacity: int = 512,
        coalesce: bool = False,
        batch_context: Callable = nullcontext,
        min_interval_seconds: float = 0.0,
    ) -> None:
        if capacity < 1:
            raise ValueError("background capacity must be positive")
        if min_interval_seconds < 0 or (min_interval_seconds and not coalesce):
            raise ValueError("only coalescible work may have a nonnegative minimum interval")
        self.capacity = 1 if coalesce else capacity
        self.coalesce = coalesce
        self._batch_context = batch_context
        self._min_interval_ns = int(min_interval_seconds * 1e9)
        self._condition = Condition()
        self._pending: deque[tuple[Callable, tuple, dict]] = deque()
        self._working = False
        self._closed = False
        self._error: BaseException | None = None
        self._failed_batch: tuple = ()
        self.submitted = self.completed = self.superseded = self.high_water = 0
        self.backpressure_ns = 0
        self._thread = Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def check(self) -> None:
        if self._error is not None:
            raise BackgroundFailure(
                f"{self._thread.name}: evidence worker failed; "
                f"{len(self._pending) + len(self._failed_batch)} tasks not confirmed durable"
            ) from self._error

    def submit(self, function: Callable, *args: Any, **kwargs: Any) -> None:
        with self._condition:
            self.check()
            if self._closed:
                raise BackgroundFailure("background lane is closed")
            if self.coalesce and self._pending:
                self._pending.clear()
                self.superseded += 1
            elif len(self._pending) >= self.capacity:
                started = perf_counter_ns()
                while len(self._pending) >= self.capacity:
                    self.check()
                    self._condition.wait(0.1)
                self.backpressure_ns += perf_counter_ns() - started
            self._pending.append((function, args, kwargs))
            self.submitted += 1
            self.high_water = max(self.high_water, len(self._pending))
            self._condition.notify_all()

    def flush(self) -> None:
        with self._condition:
            while self._pending or self._working:
                self.check()
                self._condition.wait(0.1)
            self.check()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            with self._condition:
                self._closed = True
                self._condition.notify_all()
            self._thread.join()

    def _run(self) -> None:
        next_start_ns = 0
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if self._closed and not self._pending:
                    return
                while self._min_interval_ns and (delay := next_start_ns - perf_counter_ns()) > 0:
                    self._condition.wait(delay / 1e9)
                batch = tuple(self._pending.popleft() for _ in range(min(64, len(self._pending))))
                next_start_ns = perf_counter_ns() + self._min_interval_ns
                self._working = True
                self._condition.notify_all()
            try:
                with self._batch_context():
                    for function, args, kwargs in batch:
                        function(*args, **kwargs)
            except Exception as exc:
                if not self.coalesce:
                    with self._condition:
                        self._error = exc
                        self._failed_batch = batch
                        self._working = False
                        self._condition.notify_all()
                    return
                _LOGGER.warning("optional background publication failed", exc_info=True)
            finally:
                with self._condition:
                    if self._error is None:
                        self.completed += len(batch)
                    self._working = False
                    self._condition.notify_all()
