"""WebSocket STT service. One connection = one participant track.

Client -> server: binary frames of 16 kHz mono int16 PCM; a text frame "end" to finish.
Server -> client: JSON SegmentPartial / SegmentCommitted events, then close.
"""

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from stt.engines.whisper import WhisperEngine
from stt.segmenter import SegmenterConfig


def engine_from_env() -> WhisperEngine:
    e = os.environ.get
    return WhisperEngine(
        model=e("STT_MODEL", "large-v3-turbo"),
        device=e("STT_DEVICE", "cuda"),
        compute_type=e("STT_COMPUTE_TYPE", "int8"),
        workers=int(e("STT_WORKERS", "2")),
        segmenter=SegmenterConfig(
            threshold=float(e("VAD_THRESHOLD", "0.5")),
            neg_threshold=float(e("VAD_NEG_THRESHOLD", "0.35")),
            min_silence_ms=int(e("VAD_MIN_SILENCE_MS", "500")),
            speech_pad_ms=int(e("VAD_SPEECH_PAD_MS", "100")),
            min_speech_ms=int(e("VAD_MIN_SPEECH_MS", "250")),
            max_segment_s=float(e("VAD_MAX_SEGMENT_S", "15")),
        ),
    )


def get_engine():
    if app.state.engine is None:
        app.state.engine = engine_from_env()
    return app.state.engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    if app.state.engine is None:
        await asyncio.to_thread(get_engine().warmup)
    yield


app = FastAPI(title="wakeel-stt", lifespan=lifespan)
app.state.engine = None  # tests inject a fake engine here


@app.get("/health")
def health() -> dict:
    return get_engine().health()


@app.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket, stream_id: str, speaker_id: str | None = None) -> None:
    await ws.accept()
    # Unbounded on purpose: live audio is never dropped. Chunks are stamped on receipt, so
    # latency stays honest even when the engine falls behind.
    q: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue()

    async def reader() -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    pcm = np.frombuffer(msg["bytes"], np.int16).astype(np.float32) / 32768.0
                    q.put_nowait((pcm, time.monotonic()))
                elif msg.get("text") == "end":
                    break
        finally:
            q.put_nowait(None)

    async def audio() -> AsyncIterator[tuple[np.ndarray, float]]:
        while (item := await q.get()) is not None:
            yield item

    read_task = asyncio.create_task(reader())
    try:
        async for ev in get_engine().stream_transcribe(audio(), stream_id, speaker_id or stream_id):
            await ws.send_text(ev.model_dump_json())
        await ws.close()
    except (WebSocketDisconnect, RuntimeError):
        pass  # client left mid-stream; its stream state is simply dropped
    finally:
        read_task.cancel()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("STT_HOST", "127.0.0.1"),
        port=int(os.environ.get("STT_PORT", "8010")),
    )
