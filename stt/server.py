"""WebSocket STT service. One connection = one participant track.

Client -> server: binary frames of 16 kHz mono int16 PCM; a text frame "end" to finish.
Server -> client: JSON SegmentPartial / SegmentCommitted events, then close.

Connections must carry a signed token (stt.auth) in `Authorization: Bearer` or `?token=`;
browsers may only connect from an allow-listed Origin. The stream id comes from the token.
"""

import asyncio
import logging
import os
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass

import numpy as np
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect

from stt.auth import DIAG, MIN_SECRET_CHARS, STREAM, AuthError, Claims, verify_token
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
    max_connections: int = 25
    max_per_client: int = 4
    idle_timeout_s: float = 30.0
    max_frame_bytes: int = 1 << 20
    max_backlog_s: float = 60.0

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
            max_connections=int(e("STT_MAX_CONNECTIONS", "25")),
            max_per_client=int(e("STT_MAX_PER_CLIENT", "4")),
            idle_timeout_s=float(e("STT_IDLE_TIMEOUT_S", "30")),
            max_frame_bytes=int(e("STT_MAX_FRAME_BYTES", str(1 << 20))),
            max_backlog_s=float(e("STT_MAX_BACKLOG_S", "60")),
        )


def uvicorn_kwargs(cfg: ServerConfig) -> dict:
    """Listener settings; refuses plaintext on a non-loopback interface unless explicitly allowed
    (e.g. behind a TLS-terminating proxy: STT_ALLOW_INSECURE=1)."""
    if bool(cfg.tls_cert) != bool(cfg.tls_key):
        raise RuntimeError("STT_TLS_CERT and STT_TLS_KEY must be set together")
    kw: dict = {"host": cfg.host, "port": cfg.port, "ws_max_size": cfg.max_frame_bytes}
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
owners: dict[str, str] = {}  # stream id -> client id, for the per-client cap


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}  # public: liveness only, nothing about engines or streams


@app.get("/internal/diagnostics")
def diagnostics(authorization: str | None = Header(None)) -> dict:
    try:
        verify_token(get_cfg().secret, _bearer(authorization), DIAG)
    except AuthError as e:
        raise HTTPException(
            401, "diagnostics token required", {"WWW-Authenticate": "Bearer"}
        ) from e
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


def _admit(
    ws: WebSocket, token: str | None, claimed_stream_id: str | None, claimed_speaker_id: str | None
) -> tuple[Claims, Intake]:
    """Authenticate and register the stream in one synchronous step, so two connections can never
    both pass the duplicate check. Raises AuthError; nothing is registered in that case."""
    cfg, origin = get_cfg(), ws.headers.get("origin")
    if origin is not None and origin not in cfg.allowed_origins:
        raise AuthError(f"origin {origin!r} not allowed")
    claims = verify_token(cfg.secret, _bearer(ws.headers.get("authorization")) or token, STREAM)
    if claimed_stream_id not in (None, claims.stream_id):
        raise AuthError("stream ids are server-issued; the client may not choose one")
    if claimed_speaker_id not in (None, claims.client):
        raise AuthError("identity comes from the token; the client may not claim another")
    if claims.stream_id in streams:
        raise AuthError(f"stream {claims.stream_id} is already active")
    if len(streams) >= cfg.max_connections:
        raise AuthError(f"at capacity ({cfg.max_connections} connections)")
    if sum(1 for c in owners.values() if c == claims.client) >= cfg.max_per_client:
        raise AuthError(f"client {claims.client!r} at capacity ({cfg.max_per_client})")
    intake = streams[claims.stream_id] = Intake()
    owners[claims.stream_id] = claims.client
    return claims, intake


@app.websocket("/ws/transcribe")
async def transcribe(
    ws: WebSocket,
    speaker_id: str | None = None,  # accepted only to be checked against the token
    token: str | None = None,
    stream_id: str | None = None,  # accepted only to be checked against the token's
) -> None:
    try:
        claims, intake = _admit(ws, token, stream_id, speaker_id)
    except AuthError as e:
        log.warning("ws rejected from %s: %s", ws.client.host if ws.client else "?", e)
        await ws.close(code=1008)  # before accept: the handshake fails with HTTP 403
        return
    stream_id = claims.stream_id
    speaker_id = claims.client
    try:
        await ws.accept()
        await _serve(ws, intake, stream_id, speaker_id)
    finally:
        streams.pop(stream_id, None)
        owners.pop(stream_id, None)


async def _serve(ws: WebSocket, intake: Intake, stream_id: str, speaker_id: str) -> None:
    # Read continuously into a lossless intake: chunks are stamped on receipt, so latency stays
    # honest and backlog is measured even when the engine falls behind. A stream that sends an
    # oversized frame or lets the backlog run away is closed (1009) instead of growing memory.
    cfg = get_cfg()

    async def pump() -> None:
        events = get_engine().stream_transcribe(aiter(intake), stream_id, speaker_id)
        async with aclosing(events):  # a dropped client must also release the engine's stream
            async for ev in events:
                await ws.send_text(ev.model_dump_json())

    pump_task = asyncio.create_task(pump())
    violated = False

    async def reader() -> None:
        nonlocal violated
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(ws.receive(), cfg.idle_timeout_s)
                except TimeoutError:
                    log.warning("stream %s idle for %ss: closing", stream_id, cfg.idle_timeout_s)
                    break
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    if (
                        len(msg["bytes"]) > cfg.max_frame_bytes
                        or intake.backlog_s > cfg.max_backlog_s
                    ):
                        log.warning("stream %s exceeded its memory bounds: closing", stream_id)
                        violated = True
                        pump_task.cancel()  # works even if the engine is stalled
                        break
                    pcm = np.frombuffer(msg["bytes"], np.int16).astype(np.float32) / 32768.0
                    intake.put(pcm)
                elif msg.get("text") == "end":
                    break
        finally:
            intake.close()

    read_task = asyncio.create_task(reader())
    try:
        await asyncio.wait({pump_task})
        if violated:
            await ws.close(code=1009)
        elif not pump_task.cancelled():
            pump_task.result()
            await ws.close()
    except (WebSocketDisconnect, RuntimeError):
        pass  # client left mid-stream; its stream state is simply dropped
    finally:
        read_task.cancel()
        pump_task.cancel()


if __name__ == "__main__":
    import uvicorn

    cfg = ServerConfig.from_env()
    if len(cfg.secret or "") < MIN_SECRET_CHARS:
        raise SystemExit(f"STT_AUTH_SECRET is required (>= {MIN_SECRET_CHARS} characters)")
    uvicorn.run(app, **uvicorn_kwargs(cfg))
