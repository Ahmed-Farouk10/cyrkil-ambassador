"""Lossless, monitored audio intake for one stream."""

import asyncio
import time
from collections.abc import AsyncIterator

import numpy as np

from stt.segmenter import SAMPLE_RATE


class Intake:
    """Never drops audio. Tracks backlog (audio queued but not yet consumed) so the engine
    can shed partials when it falls behind; max_backlog_s is the queue-depth metric."""

    def __init__(self) -> None:
        self._q: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue()
        self._samples = 0
        self.max_backlog_s = 0.0

    @property
    def backlog_s(self) -> float:
        return self._samples / SAMPLE_RATE

    def put(self, chunk: np.ndarray, arrived: float | None = None) -> None:
        self._q.put_nowait((chunk, time.monotonic() if arrived is None else arrived))
        self._samples += len(chunk)
        self.max_backlog_s = max(self.max_backlog_s, self.backlog_s)

    def close(self) -> None:
        self._q.put_nowait(None)

    async def __aiter__(self) -> AsyncIterator[tuple[np.ndarray, float, float]]:
        """Yields (chunk, arrival time, backlog_s still queued behind it)."""
        while (item := await self._q.get()) is not None:
            chunk, arrived = item
            self._samples -= len(chunk)
            yield chunk, arrived, self.backlog_s
