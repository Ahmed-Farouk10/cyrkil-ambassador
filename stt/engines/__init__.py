"""Pluggable STT engines. Each engine turns one track's audio into typed events."""

from collections.abc import AsyncIterator
from typing import Protocol

import numpy as np

from stt.events import SegmentCommitted, SegmentPartial, StreamLagging
from stt.segmenter import FRAME

# (float32 mono 16 kHz chunk of any size, time.monotonic() at arrival, backlog_s behind it)
AudioItem = tuple[np.ndarray, float, float]


class Engine(Protocol):
    name: str

    def stream_transcribe(
        self, audio: AsyncIterator[AudioItem], stream_id: str, speaker_id: str
    ) -> AsyncIterator[SegmentPartial | SegmentCommitted | StreamLagging]:
        """Arrival time, not processing time, anchors latency: processing can lag behind.
        Confidence is carried on each event."""
        ...

    def health(self) -> dict: ...


async def frames(audio: AsyncIterator[AudioItem]) -> AsyncIterator[AudioItem]:
    """Re-chunk into FRAME-sample frames, each stamped with its chunk's arrival and backlog."""
    rest = np.zeros(0, np.float32)
    arrived = backlog = 0.0
    async for chunk, arrived, backlog in audio:
        rest = np.concatenate([rest, chunk.astype(np.float32, copy=False)])
        n = len(rest) // FRAME * FRAME
        for i in range(0, n, FRAME):
            yield rest[i : i + FRAME], arrived, backlog
        rest = rest[n:]
    if len(rest):
        yield np.pad(rest, (0, FRAME - len(rest))), arrived, backlog
