"""Security tests for the STT WebSocket service (CYRKIL assessment W-SEC-01).

The engine is faked: these tests exercise admission (auth, origin, TLS config), not speech.
Server settings come from environment variables, the same way a deployment sets them.
"""

import asyncio
import contextlib
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from stt import server
from stt.events import StreamLagging

SECRET = "test-secret-" + "x" * 32
ORIGIN = "https://dashboard.example"


class FakeEngine:
    """Emits one event per audio chunk; records which stream ids it served and closed."""

    name = "fake"

    def __init__(self) -> None:
        self.served: list[str] = []
        self.closed: list[str] = []

    def health(self) -> dict:
        return {"engine": self.name, "model_loaded": True, "errors": 0, "lag_events": 0}

    async def stream_transcribe(self, audio, stream_id, speaker_id):
        self.served.append(stream_id)
        try:
            async for _ in audio:
                yield StreamLagging(
                    stream_id=stream_id,
                    speaker_id=speaker_id,
                    engine=self.name,
                    lagging=False,
                    backlog_s=0.0,
                    high_water_s=3.0,
                )
        finally:
            self.closed.append(stream_id)


@pytest.fixture
def make_client(monkeypatch):
    """make_client(**env) -> TestClient wired to a fresh FakeEngine (client.engine)."""

    def make(**env):
        monkeypatch.setenv("STT_AUTH_SECRET", SECRET)
        monkeypatch.setenv("STT_ALLOWED_ORIGINS", ORIGIN)
        for key, value in env.items():
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, str(value))
        server.app.state.cfg = None  # re-read the environment
        server.streams.clear()
        engine = server.app.state.engine = FakeEngine()
        client = TestClient(server.app)
        client.engine = engine
        return client

    yield make
    server.app.state.engine = None
    server.app.state.cfg = None
    server.streams.clear()


def mint(client_id="alice", *, scope="stream", ttl_s=60, secret=SECRET) -> str:
    from stt.auth import issue_token  # imported here so a missing module fails one test, not all

    return issue_token(secret, client=client_id, scope=scope, ttl_s=ttl_s)


def connect(client, token=None, *, origin=None, header=False, speaker=None, stream_id=None):
    headers = {}
    if origin:
        headers["origin"] = origin
    url = f"/ws/transcribe?x=1{f'&speaker_id={speaker}' if speaker else ''}"
    if stream_id:
        url += f"&stream_id={stream_id}"
    if token and header:
        headers["authorization"] = f"Bearer {token}"
    elif token:
        url += f"&token={token}"
    return client.websocket_connect(url, headers=headers)


def pcm() -> bytes:
    return np.zeros(320, np.int16).tobytes()


def assert_rejected(client, token=None, **kw):
    with pytest.raises(WebSocketDisconnect), connect(client, token, **kw):
        pass
    assert client.engine.served == [], "engine must never see a rejected connection"


# --- W-SEC-01: authentication ------------------------------------------------------------


def test_no_token_is_rejected(make_client):
    # stream_id supplied so the pre-fix handler (which needed one) is actually reached
    assert_rejected(make_client(), stream_id="s1")


def test_garbage_token_is_rejected(make_client):
    assert_rejected(make_client(), "not-a-token", stream_id="s1")


def test_tampered_token_is_rejected(make_client):
    token = mint()
    head, body, sig = token.split(".")
    forged = f"{head}.{body[:-2]}AA.{sig}"
    assert_rejected(make_client(), forged)


def test_token_signed_with_another_secret_is_rejected(make_client):
    assert_rejected(make_client(), mint(secret="other-secret-" + "y" * 32))


def test_expired_token_is_rejected(make_client):
    assert_rejected(make_client(), mint(ttl_s=-1))


def test_diagnostics_scope_cannot_open_a_stream(make_client):
    assert_rejected(make_client(), mint(scope="diag"))


def test_valid_token_is_accepted_via_query_and_header(make_client):
    client = make_client()
    for header in (False, True):
        with connect(client, mint(), header=header) as ws:
            ws.send_bytes(pcm())
            ws.send_text("end")
            assert ws.receive().get("text")


def test_missing_secret_fails_closed(make_client):
    client = make_client(STT_AUTH_SECRET=None)
    assert_rejected(client, mint())


def test_short_secret_is_refused_at_issue_time():
    from stt.auth import AuthError, issue_token

    with pytest.raises(AuthError):
        issue_token("short", client="alice")


# --- W-SEC-01: origin allow-list -----------------------------------------------------------


def test_wrong_origin_is_rejected_even_with_a_valid_token(make_client):
    assert_rejected(make_client(), mint(), origin="https://evil.example")


def test_allowed_origin_is_accepted(make_client):
    client = make_client()
    with connect(client, mint(), origin=ORIGIN) as ws:
        ws.send_text("end")


def test_empty_allow_list_rejects_every_browser_origin(make_client):
    client = make_client(STT_ALLOWED_ORIGINS="")
    assert_rejected(client, mint(), origin=ORIGIN)


# --- W-SEC-01: TLS-ready configuration -------------------------------------------------------


def test_plaintext_on_a_public_interface_is_refused(monkeypatch):
    from stt.server import ServerConfig, uvicorn_kwargs

    monkeypatch.setenv("STT_AUTH_SECRET", SECRET)
    monkeypatch.setenv("STT_HOST", "0.0.0.0")  # noqa: S104
    monkeypatch.delenv("STT_TLS_CERT", raising=False)
    monkeypatch.delenv("STT_TLS_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TLS"):
        uvicorn_kwargs(ServerConfig.from_env())


def test_tls_files_are_passed_to_uvicorn(monkeypatch):
    from stt.server import ServerConfig, uvicorn_kwargs

    monkeypatch.setenv("STT_AUTH_SECRET", SECRET)
    monkeypatch.setenv("STT_HOST", "0.0.0.0")  # noqa: S104
    monkeypatch.setenv("STT_TLS_CERT", "/certs/fullchain.pem")
    monkeypatch.setenv("STT_TLS_KEY", "/certs/privkey.pem")
    kw = uvicorn_kwargs(ServerConfig.from_env())
    assert (kw["ssl_certfile"], kw["ssl_keyfile"]) == ("/certs/fullchain.pem", "/certs/privkey.pem")


def test_loopback_without_tls_is_allowed(monkeypatch):
    from stt.server import ServerConfig, uvicorn_kwargs

    monkeypatch.setenv("STT_AUTH_SECRET", SECRET)
    monkeypatch.setenv("STT_HOST", "127.0.0.1")
    monkeypatch.delenv("STT_TLS_CERT", raising=False)
    monkeypatch.delenv("STT_TLS_KEY", raising=False)
    assert "ssl_certfile" not in uvicorn_kwargs(ServerConfig.from_env())


# --- W-ISO-02: stream ids are server-issued and unique -----------------------------------------


def test_second_connection_claiming_an_active_stream_is_rejected(make_client):
    client = make_client()
    token = mint()
    with connect(client, token) as first:
        first.send_bytes(pcm())
        assert first.receive().get("text")
        with pytest.raises(WebSocketDisconnect), connect(client, token):
            pass
        # the first stream is untouched: still registered, still served
        first.send_bytes(pcm())
        assert first.receive().get("text")
        assert len(client.engine.served) == 1
        assert len(server.streams) == 1
        first.send_text("end")


def test_client_cannot_pick_its_own_stream_id(make_client):
    client = make_client()
    assert_rejected(client, mint(), stream_id="meetingA")


def test_stream_id_is_free_again_after_disconnect(make_client):
    client = make_client()
    token = mint()
    for _ in range(2):  # reconnect within the token's lifetime is allowed once the first is gone
        with connect(client, token) as ws:
            ws.send_text("end")
            while ws.receive().get("text"):
                pass
    assert len(client.engine.served) == 2
    assert server.streams == {}


def test_stream_ids_are_server_issued_and_unique(make_client):
    from stt.auth import verify_token

    client = make_client()
    tokens = [mint(f"c{i}") for i in range(5)]
    sids = {verify_token(SECRET, t, "stream").stream_id for t in tokens}
    assert len(sids) == 5
    with connect(client, tokens[0]) as ws:
        ws.send_text("end")
    assert client.engine.served == [verify_token(SECRET, tokens[0], "stream").stream_id]


# --- W-DOS-01: connection caps, idle timeout, clean-up ---------------------------------------


def test_default_limits(monkeypatch):
    from stt.server import ServerConfig

    for var in ("STT_MAX_CONNECTIONS", "STT_MAX_PER_CLIENT", "STT_IDLE_TIMEOUT_S"):
        monkeypatch.delenv(var, raising=False)
    cfg = ServerConfig.from_env()
    assert (cfg.max_connections, cfg.max_per_client, cfg.idle_timeout_s) == (25, 4, 30.0)


def test_connection_26_is_rejected_at_a_cap_of_25_and_state_is_freed(make_client):
    client = make_client(STT_MAX_CONNECTIONS=25, STT_MAX_PER_CLIENT=25)
    with contextlib.ExitStack() as stack:
        for i in range(25):
            stack.enter_context(connect(client, mint(f"client{i}")))
        assert len(server.streams) == 25
        with pytest.raises(WebSocketDisconnect), connect(client, mint("client26")):
            pass
        assert len(client.engine.served) == 25, "the rejected connection must not reach the engine"
    # all 25 disconnected: every slot and every engine stream is released
    assert server.streams == {}
    assert sorted(client.engine.closed) == sorted(client.engine.served)
    with contextlib.ExitStack() as stack:
        for i in range(25):
            stack.enter_context(connect(client, mint(f"again{i}")))


def test_per_client_cap_does_not_starve_other_clients(make_client):
    client = make_client(STT_MAX_CONNECTIONS=25, STT_MAX_PER_CLIENT=2)
    with contextlib.ExitStack() as stack:
        for _ in range(2):
            stack.enter_context(connect(client, mint("alice")))
        with pytest.raises(WebSocketDisconnect), connect(client, mint("alice")):
            pass
        stack.enter_context(connect(client, mint("bob")))


def test_idle_connection_is_dropped_and_its_state_freed(make_client):
    client = make_client(STT_IDLE_TIMEOUT_S=0.3)
    with connect(client, mint()):
        time.sleep(1.0)  # never sends anything
        assert server.streams == {}
    assert len(client.engine.closed) == 1


def test_active_connection_is_not_dropped_by_the_idle_timeout(make_client):
    client = make_client(STT_IDLE_TIMEOUT_S=0.5)
    with connect(client, mint()) as ws:
        for _ in range(8):
            ws.send_bytes(pcm())
            time.sleep(0.1)
        assert len(server.streams) == 1
        ws.send_text("end")


def test_abrupt_disconnect_releases_engine_and_registry(make_client):
    client = make_client()
    with connect(client, mint()) as ws:
        ws.send_bytes(pcm())
        assert ws.receive().get("text")
    # left without sending "end"
    assert server.streams == {}
    assert len(client.engine.closed) == 1


# --- W-SEC-02/03: public /health is minimal; diagnostics need a token ---------------------------


def test_public_health_returns_only_status_even_with_a_live_stream(make_client):
    client = make_client()
    with connect(client, mint()) as ws:
        ws.send_bytes(pcm())
        assert ws.receive().get("text")
        assert client.get("/health").json() == {"status": "ok"}
        ws.send_text("end")


def test_diagnostics_require_a_diag_token(make_client):
    client = make_client()
    assert client.get("/internal/diagnostics").status_code == 401
    wrong_scope = mint(scope="stream")
    assert client.get("/internal/diagnostics", headers=bearer(wrong_scope)).status_code == 401
    forged = mint(scope="diag", secret="other-secret-" + "y" * 32)
    assert client.get("/internal/diagnostics", headers=bearer(forged)).status_code == 401
    expired = mint(scope="diag", ttl_s=-1)
    assert client.get("/internal/diagnostics", headers=bearer(expired)).status_code == 401


def test_diagnostics_show_engine_and_streams_to_an_operator(make_client):
    from stt.auth import verify_token

    client = make_client()
    stream = mint()
    sid = verify_token(SECRET, stream, "stream").stream_id
    with connect(client, stream) as ws:
        ws.send_bytes(pcm())
        assert ws.receive().get("text")
        r = client.get("/internal/diagnostics", headers=bearer(mint("ops", scope="diag")))
        assert r.status_code == 200
        body = r.json()
        assert body["engine"] == "fake"
        assert set(body["streams"]) == {sid}
        assert {"backlog_s", "max_backlog_s"} <= set(body["streams"][sid])
        ws.send_text("end")


def bearer(token):
    return {"authorization": f"Bearer {token}"}


# --- Identity binding: who a stream belongs to comes from the token, never from the client -----


def test_client_cannot_claim_another_speakers_identity(make_client):
    client = make_client()
    assert_rejected(client, mint("alice"), speaker="bob")


def test_speaker_identity_in_events_is_the_tokens_client(make_client):
    import json

    client = make_client()
    with client.websocket_connect(f"/ws/transcribe?token={mint('alice')}") as ws:  # no speaker_id
        ws.send_bytes(pcm())
        event = json.loads(ws.receive()["text"])
        ws.send_text("end")
    assert event["speaker_id"] == "alice"


# --- W-DOS-01 follow-up: memory bounds (one huge frame, or audio faster than it is consumed) ----


class StalledEngine(FakeEngine):
    """Never reads its audio, like a GPU that has fallen far behind."""

    async def stream_transcribe(self, audio, stream_id, speaker_id):
        self.served.append(stream_id)
        try:
            await asyncio.sleep(30)
            yield  # pragma: no cover - makes this an async generator
        finally:
            self.closed.append(stream_id)


def test_memory_bound_defaults(monkeypatch):
    from stt.server import ServerConfig

    for var in ("STT_MAX_FRAME_BYTES", "STT_MAX_BACKLOG_S"):
        monkeypatch.delenv(var, raising=False)
    cfg = ServerConfig.from_env()
    assert (cfg.max_frame_bytes, cfg.max_backlog_s) == (1 << 20, 60.0)


def test_listener_limits_websocket_frames_at_the_protocol_level(monkeypatch):
    from stt.server import ServerConfig, uvicorn_kwargs

    monkeypatch.setenv("STT_AUTH_SECRET", SECRET)
    monkeypatch.setenv("STT_MAX_FRAME_BYTES", "4096")
    assert uvicorn_kwargs(ServerConfig.from_env())["ws_max_size"] == 4096


def test_oversized_frame_closes_the_stream_and_frees_state(make_client):
    client = make_client(STT_MAX_FRAME_BYTES=1000)
    with connect(client, mint()) as ws:
        ws.send_bytes(b"\0" * 2000)
        time.sleep(0.5)
        assert server.streams == {}
    assert len(client.engine.closed) == 1


def test_runaway_backlog_closes_the_stream_even_if_the_engine_is_stalled(make_client):
    client = make_client(STT_MAX_BACKLOG_S=1)
    client.engine = server.app.state.engine = StalledEngine()
    with connect(client, mint()) as ws:
        for _ in range(300):  # 6 s of audio into a 1 s cap, engine reading nothing
            ws.send_bytes(pcm())
        time.sleep(0.5)
        assert server.streams == {}
    assert len(client.engine.closed) == 1
