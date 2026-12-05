"""WebSocket STT service. One connection = one participant track.

Client -> server: binary frames of 16 kHz mono int16 PCM; a text frame "end" to finish.
Server -> client: JSON SegmentPartial / SegmentCommitted events, then close.

Connections must carry a signed token (stt.auth) in `Authorization: Bearer` or `?token=`;
browsers may only connect from an allow-listed Origin. The stream id comes from the token.
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from stt.auth import MIN_SECRET_CHARS, STREAM, AuthError, Claims, verify_token
from stt.engines.whisper import WhisperEngine
from stt.hallucination import GuardConfig
from stt.intake import Intake
from stt.segmenter import SegmenterConfig

log = logging.getLogger(__name__)
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@dataclass(frozen=True)
class ServerConfig:
    secret: str | None
    allowed_origins: frozenset[str]
    host: str
    port: int
    tls_cert: str | None
    tls_key: str | None
    allow_insecure: bool

    @classmethod
    def from_env(cls) -> "ServerConfig":
        e = os.environ.get
        origins = (o.strip() for o in e("STT_ALLOWED_ORIGINS", "").split(","))
        return cls(
            secret=e("STT_AUTH_SECRET") or None,
            allowed_origins=frozenset(o for o in origins if o),
            host=e("STT_HOST", "127.0.0.1"),
            port=int(e("STT_PORT", "8010")),
            tls_cert=e("STT_TLS_CERT") or None,
            tls_key=e("STT_TLS_KEY") or None,
            allow_insecure=e("STT_ALLOW_INSECURE") == "1",
        )


def uvicorn_kwargs(cfg: ServerConfig) -> dict:
    """Listener settings; refuses plaintext on a non-loopback interface unless explicitly allowed
    (e.g. behind a TLS-terminating proxy: STT_ALLOW_INSECURE=1)."""
    if bool(cfg.tls_cert) != bool(cfg.tls_key):
        raise RuntimeError("STT_TLS_CERT and STT_TLS_KEY must be set together")
    kw: dict = {"host": cfg.host, "port": cfg.port}
    if cfg.tls_cert:
        kw.update(ssl_certfile=cfg.tls_cert, ssl_keyfile=cfg.tls_key)
    elif cfg.host not in LOOPBACK and not cfg.allow_insecure:
        raise RuntimeError(
            f"refusing plaintext on {cfg.host}: set STT_TLS_CERT/STT_TLS_KEY (or "
            "STT_ALLOW_INSECURE=1 behind a TLS-terminating proxy)"
        )
    return kw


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


def get_cfg() -> ServerConfig:
    if app.state.cfg is None:
        app.state.cfg = ServerConfig.from_env()
    return app.state.cfg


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
app.state.cfg = None  # read from the environment on first use; tests reset it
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


def _bearer(authorization: str | None) -> str | None:
    scheme, _, value = (authorization or "").partition(" ")
    return value.strip() if scheme.lower() == "bearer" else None


async def _authenticate(ws: WebSocket, token: str | None) -> Claims | None:
    """Claims for an acceptable connection, else None after closing it (pre-accept: HTTP 403)."""
    cfg, origin = get_cfg(), ws.headers.get("origin")
    try:
        if origin is not None and origin not in cfg.allowed_origins:
            raise AuthError(f"origin {origin!r} not allowed")
        return verify_token(cfg.secret, _bearer(ws.headers.get("authorization")) or token, STREAM)
    except AuthError as e:
        log.warning("ws rejected from %s: %s", ws.client.host if ws.client else "?", e)
        await ws.close(code=1008)
        return None


@app.websocket("/ws/transcribe")
async def transcribe(
    ws: WebSocket, speaker_id: str | None = None, token: str | None = None
) -> None:
    claims = await _authenticate(ws, token)
    if claims is None:
        return
    stream_id = claims.stream_id  # server-issued; a client-supplied id is never used
    speaker_id = (speaker_id or claims.client)[:64]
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
        async for ev in get_engine().stream_transcribe(aiter(intake), stream_id, speaker_id):
            await ws.send_text(ev.model_dump_json())
        await ws.close()
    except (WebSocketDisconnect, RuntimeError):
        pass  # client left mid-stream; its stream state is simply dropped
    finally:
        read_task.cancel()
        streams.pop(stream_id, None)


if __name__ == "__main__":
    import uvicorn

    cfg = ServerConfig.from_env()
    if len(cfg.secret or "") < MIN_SECRET_CHARS:
        raise SystemExit(f"STT_AUTH_SECRET is required (>= {MIN_SECRET_CHARS} characters)")
    uvicorn.run(app, **uvicorn_kwargs(cfg))
