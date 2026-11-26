"""Action queue that exponentially ensembles overlapping action chunks (ACT temporal ensembling)."""

from __future__ import annotations

from typing import Any

import numpy as np
from physicalai.runtime import ChunkedActionQueue


class EnsembleActionQueue(ChunkedActionQueue):
    """Average every chunk that covers the current step instead of replacing the queue.

    Each pushed chunk starts at the current step (number of actions popped so far).
    ``pop`` returns ``sum(w_i * a_i) / sum(w_i)`` over the chunks covering the step,
    ordered oldest first with ``w_i = exp(-decay * i)``. ``decay > 0`` favours older
    chunks, which retain the deeper, higher-displacement steps; ``0`` is a plain mean.
    """

    def __init__(self, decay: float = 0.01, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        self._decay = decay
        self._chunks: list[tuple[int, np.ndarray]] = []
        self._step = 0

    def push_chunk(self, chunk: np.ndarray, offset: int = 0) -> None:
        with self._lock:
            self._chunks.append((self._step, np.asarray(chunk[offset:], dtype=np.float64)))

    def pop(self) -> np.ndarray | None:
        with self._lock:
            self._chunks = [(s, c) for s, c in self._chunks if s + len(c) > self._step]
            if not self._chunks:
                self._consecutive_holds += 1
                self._total_holds += 1
                return None
            actions = np.stack([c[self._step - s] for s, c in self._chunks])
            weights = np.exp(-self._decay * np.arange(len(actions)))
            self._step += 1
            self._consecutive_holds = 0
            self._total_pops += 1
            return (weights[:, None] * actions).sum(axis=0) / weights.sum()

    def peek_remaining(self) -> np.ndarray | None:
        with self._lock:
            end = max((s + len(c) for s, c in self._chunks), default=self._step)
            if end <= self._step:
                return None
            newest_start, newest = self._chunks[-1]
            return newest[self._step - newest_start :]

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._remaining_locked()

    def _remaining_locked(self) -> int:
        return max((s + len(c) - self._step for s, c in self._chunks), default=0)

    def below_threshold(self, threshold: int) -> bool:
        with self._lock:
            return self._remaining_locked() < threshold

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._consecutive_holds = 0

    def reset(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._step = 0
            self._consecutive_holds = 0
            self._total_holds = 0
            self._total_pops = 0


__all__ = ["EnsembleActionQueue"]
