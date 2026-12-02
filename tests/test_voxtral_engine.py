"""Voxtral engine against a fake vLLM /v1/realtime server (protocol + text attribution)."""

import asyncio
import base64
import json
import time

import numpy as np
import websockets

from stt.agreement import retracted_words
from stt.engines import voxtral
from stt.engines.voxtral import VoxtralEngine
from stt.segmenter import SegmenterConfig

SR = 16000


class EnergyVAD:
    def __call__(self, frame):
        return 1.0 if np.sqrt(np.mean(frame**2)) > 0.01 else 0.0


async def fake_vllm(ws):
    """Emits one word per ~0.5 s of loud audio, like a streaming ASR with fixed delay."""
    await ws.send(json.dumps({"type": "session.created", "id": "sess-1"}))
    loud, words = 0, 0
    async for raw in ws:
        msg = json.loads(raw)
        if msg["type"] == "input_audio_buffer.append":
            pcm = np.frombuffer(base64.b64decode(msg["audio"]), np.int16) / 32768
            loud += np.sqrt(np.mean(pcm**2)) > 0.01
            if loud >= 15:
                loud, words = 0, words + 1
                # real vLLM streams sub-word pieces: " wo" + "rd3" style
                for piece in (f" w{words}", "x", "y"):
                    await ws.send(json.dumps({"type": "transcription.delta", "delta": piece}))
        elif msg["type"] == "input_audio_buffer.commit" and msg.get("final"):
            await ws.send(json.dumps({"type": "transcription.done", "text": ""}))


def test_voxtral_engine_commits_streamed_text_per_segment(monkeypatch):
    monkeypatch.setattr(voxtral, "StreamingVAD", EnergyVAD)
    t = np.arange(SR * 6) / SR
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    on = ((t > 0.5) & (t < 2.0)) | ((t > 3.0) & (t < 4.5))  # two utterances
    audio = np.where(on, tone, 0).astype(np.float32)

    async def go():
        async with websockets.serve(fake_vllm, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            eng = VoxtralEngine(
                url=f"ws://127.0.0.1:{port}/v1/realtime",
                segmenter=SegmenterConfig(min_silence_ms=300),
                commit_grace_s=0.05,
            )

            async def items():
                loop = asyncio.get_running_loop()
                t0 = loop.time()
                for i in range(0, len(audio), 320):  # real-time pacing, 4x speed
                    await asyncio.sleep(max(0, t0 + i / SR / 4 - loop.time()))
                    yield audio[i : i + 320], time.monotonic(), 0.0

            return [e async for e in eng.stream_transcribe(items(), "s", "alice")]

    events = asyncio.run(go())
    committed = [e for e in events if e.type == "segment_committed"]
    words = " ".join(c.text for c in committed).split()
    assert words == [f"w{i}xy" for i in range(1, len(words) + 1)] and len(words) >= 4
    assert len(committed) >= 2 and committed[0].text  # first utterance got its own text
    # stable words are never retracted: each partial's stable text extends the previous one
    for seq in {e.seq for e in events if e.type == "segment_partial"}:
        stable = [e.stable_text for e in events if e.type == "segment_partial" and e.seq == seq]
        final = next(c.text for c in committed if c.seq == seq)
        assert retracted_words([s.split() for s in stable], final.split()) == 0
    assert all(" " not in e.unstable_text for e in events if e.type == "segment_partial")
    assert all(c.speaker_id == "alice" and c.engine == "voxtral-fp8" for c in committed)


def test_split_last_word():
    assert voxtral.split_last_word(" hello wor") == ("hello", "wor")
    assert voxtral.split_last_word("") == ("", "")
