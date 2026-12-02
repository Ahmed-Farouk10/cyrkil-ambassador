"""WebSocket STT service. One connection = one participant track.

Client -> server: binary frames of 16 kHz mono int16 PCM; a text frame "end" to finish.
Server -> client: JSON SegmentPartial / SegmentCommitted events, then close.
"""

import asyncio
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from stt.engines.whisper import WhisperEngine
from stt.hallucination import GuardConfig
from stt.intake import Intake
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
        guards=GuardConfig(
            no_speech_prob_max=float(e("STT_NO_SPEECH_PROB_MAX", "0.6")),
            compression_ratio_max=float(e("STT_COMPRESSION_RATIO_MAX", "2.4")),
            blocklist_low_conf_max=float(e("STT_BLOCKLIST_LOW_CONF_MAX", "0.6")),
        ),
        high_water_s=float(e("STT_HIGH_WATER_S", "3")),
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
streams: dict[str, Intake] = {}  # live streams, for the queue-depth metric


@app.get("/health")
def health() -> dict:
    return {
        **get_engine().health(),
        "streams": {
            sid: {"backlog_s": round(i.backlog_s, 3), "max_backlog_s": round(i.max_backlog_s, 3)}
            for sid, i in streams.items()
        },
    }


@app.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket, stream_id: str, speaker_id: str | None = None) -> None:
    await ws.accept()
    # Read continuously into a lossless intake: chunks are stamped on receipt, so latency stays
    # honest and backlog is measured even when the engine falls behind.
    intake = streams[stream_id] = Intake()

    async def reader() -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    pcm = np.frombuffer(msg["bytes"], np.int16).astype(np.float32) / 32768.0
                    intake.put(pcm)
                elif msg.get("text") == "end":
                    break
        finally:
            intake.close()

    read_task = asyncio.create_task(reader())
    try:
        async for ev in get_engine().stream_transcribe(
            aiter(intake), stream_id, speaker_id or stream_id
        ):
            await ws.send_text(ev.model_dump_json())
        await ws.close()
    except (WebSocketDisconnect, RuntimeError):
        pass  # client left mid-stream; its stream state is simply dropped
    finally:
        read_task.cancel()
        streams.pop(stream_id, None)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("STT_HOST", "127.0.0.1"),
        port=int(os.environ.get("STT_PORT", "8010")),
    )
