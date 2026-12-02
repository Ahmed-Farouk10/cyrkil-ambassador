"""Audio sources -> float32 mono 16 kHz chunks. Never drops audio: queues are unbounded."""

import asyncio
import time
from collections.abc import AsyncIterator

import numpy as np

SAMPLE_RATE = 16_000


def load_file(path: str) -> np.ndarray:
    """Any format PyAV reads (wav, mp3, mp4 audio track...), resampled to 16 kHz mono."""
    from faster_whisper.audio import decode_audio

    return decode_audio(path, sampling_rate=SAMPLE_RATE)


async def paced(
    audio: np.ndarray, chunk_ms: int = 20, realtime: bool = True
) -> AsyncIterator[np.ndarray]:
    """Yield audio in chunks; with realtime=True, at the speed a live speaker would produce it."""
    n = SAMPLE_RATE * chunk_ms // 1000
    t0 = time.monotonic()
    for i in range(0, len(audio), n):
        if realtime:
            await asyncio.sleep(max(0.0, t0 + (i + n) / SAMPLE_RATE - time.monotonic()))
        else:
            await asyncio.sleep(0)  # let other streams run
        yield audio[i : i + n]


async def microphone(
    device: int | str | None = None, chunk_ms: int = 20
) -> AsyncIterator[np.ndarray]:
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[np.ndarray] = asyncio.Queue()

    def callback(indata, frames, t, status):
        loop.call_soon_threadsafe(q.put_nowait, indata[:, 0].copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=SAMPLE_RATE * chunk_ms // 1000,
        device=device,
        callback=callback,
    ):
        while True:
            yield await q.get()
