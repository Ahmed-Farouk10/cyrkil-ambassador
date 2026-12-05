"""Two concurrent WebSocket streams through the real engine loop (VAD + model faked, no GPU)."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stt import server
from stt.auth import issue_token, verify_token
from stt.engines import whisper
from stt.engines.whisper import Hypothesis, WhisperEngine
from stt.segmenter import SegmenterConfig

SECRET = "test-secret-" + "x" * 32


class EnergyVAD:  # speech = loud frame; deterministic stand-in for Silero
    def __call__(self, frame):
        return 1.0 if np.sqrt(np.mean(frame**2)) > 0.01 else 0.0


async def _inline(
    fn, *args
):  # run the fake model inline: partial timing must not depend on threads
    return fn(*args)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("STT_AUTH_SECRET", SECRET)
    server.app.state.cfg = None
    monkeypatch.setattr(whisper, "StreamingVAD", EnergyVAD)
    monkeypatch.setattr(whisper.asyncio, "to_thread", _inline)
    lang = {}

    def fake_transcribe(self, audio, beam_size=5):
        # "language" encodes the tone frequency, so each stream's text proves which audio it got
        spectrum = np.abs(np.fft.rfft(audio))
        freq = round(np.argmax(spectrum) * 16000 / len(audio), -1)
        return Hypothesis(f"tone {freq:.0f}", lang.get(freq, "en"), 0.9, 0.8, 1.0, [])

    monkeypatch.setattr(WhisperEngine, "transcribe", fake_transcribe)
    server.app.state.engine = WhisperEngine(
        segmenter=SegmenterConfig(min_silence_ms=300), partial_every_s=0.5
    )
    yield TestClient(server.app)
    server.app.state.engine = None
    server.app.state.cfg = None


def utterance(freq):
    t = np.arange(16000 * 2) / 16000
    tone = 0.3 * np.sin(2 * np.pi * freq * t)
    audio = np.concatenate([np.zeros(8000), tone, np.zeros(16000)])
    return (audio * 32767).astype(np.int16)


def test_two_streams_are_independent_and_concurrent(client):
    tok_a = issue_token(SECRET, client="alice")
    tok_b = issue_token(SECRET, client="bob")
    sid = {n: verify_token(SECRET, t, "stream").stream_id for n, t in (("A", tok_a), ("B", tok_b))}
    with (
        client.websocket_connect(f"/ws/transcribe?speaker_id=alice&token={tok_a}") as a,
        client.websocket_connect(f"/ws/transcribe?speaker_id=bob&token={tok_b}") as b,
    ):
        pa, pb = utterance(200), utterance(440)
        for i in range(0, len(pa), 320):  # interleave 20 ms chunks across both streams
            a.send_bytes(pa[i : i + 320].tobytes())
            b.send_bytes(pb[i : i + 320].tobytes())
        a.send_text("end")
        b.send_text("end")
        events = {}
        for name, ws in (("A", a), ("B", b)):
            evs = []
            while (msg := ws.receive()).get("text"):
                evs.append(json.loads(msg["text"]))
            events[name] = evs

    for name, speaker, text in (("A", "alice", "tone 200"), ("B", "bob", "tone 440")):
        committed = [e for e in events[name] if e["type"] == "segment_committed"]
        assert len(committed) == 1
        c = committed[0]
        assert (c["stream_id"], c["speaker_id"], c["text"]) == (sid[name], speaker, text)
        assert c["latency_ms"] is not None and c["latency_ms"] >= 0
        assert c["start_s"] == pytest.approx(0.5 - 0.1, abs=0.04)  # onset minus speech pad
        assert any(e["type"] == "segment_partial" for e in events[name])
