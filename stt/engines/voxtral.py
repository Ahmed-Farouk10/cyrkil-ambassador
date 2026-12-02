"""Engine (b): Voxtral Realtime served by vLLM (/v1/realtime), bake-off use (ADR 0002).

One vLLM session per track; all audio is forwarded continuously (the model is natively
streaming). The same local VAD segmenter as the Whisper engine decides segment boundaries,
so both engines are measured with identical endpointing. Voxtral's output is append-only
text deltas: partials never revise (flicker 0 by construction) and there is no language or
confidence, so those fields are None and the confidence-based guards don't apply.
"""

import asyncio
import base64
import json
import time
from collections.abc import AsyncIterator

import numpy as np
import websockets

from stt.engines import AudioItem, frames
from stt.events import SegmentCommitted, SegmentPartial, StreamLagging
from stt.segmenter import SAMPLE_RATE, Segmenter, SegmenterConfig
from stt.vad import StreamingVAD


def split_last_word(text: str) -> tuple[str, str]:
    """(complete words, trailing word that may still grow). Deltas are sub-word pieces and a
    new word starts with a space, so the last word is complete only once text follows it."""
    words = text.split()
    return " ".join(words[:-1]), (words[-1] if words else "")


class VoxtralEngine:
    def __init__(
        self,
        url: str = "ws://127.0.0.1:8011/v1/realtime",
        model: str = "mistralai/Voxtral-Mini-4B-Realtime-2602",
        name: str = "voxtral-fp8",
        segmenter: SegmenterConfig | None = None,
        commit_grace_s: float = 0.2,
        high_water_s: float = 3.0,
        done_timeout_s: float = 10.0,
    ) -> None:
        self.url, self.model, self.name = url, model, name
        self.segmenter_cfg = segmenter or SegmenterConfig()
        # shortcut: text is attributed to a segment by arrival time (close + grace); words that
        # arrive later land in the next segment. Per-file WER is unaffected; per-segment
        # boundaries can shift by a word. Upgrade: use token timestamps if vLLM exposes them.
        self.commit_grace_s = commit_grace_s
        self.high_water_s = high_water_s
        self.done_timeout_s = done_timeout_s
        self.errors = 0
        self.lag_events = 0

    def health(self) -> dict:
        return {"engine": self.name, "url": self.url, "errors": self.errors}

    async def stream_transcribe(
        self, audio: AsyncIterator[AudioItem], stream_id: str, speaker_id: str
    ) -> AsyncIterator[SegmentPartial | SegmentCommitted | StreamLagging]:
        base = dict(stream_id=stream_id, speaker_id=speaker_id, engine=self.name)
        vad, seg = StreamingVAD(), Segmenter(self.segmenter_cfg)
        deltas: list[tuple[float, str]] = []  # (arrival, text)
        new_text = asyncio.Event()
        done = asyncio.Event()

        try:
            ws = await websockets.connect(self.url, max_size=None)
        except OSError:
            self.errors += 1
            raise
        async with ws:
            first = json.loads(await ws.recv())
            if first.get("type") != "session.created":
                raise RuntimeError(f"vLLM realtime: unexpected {first}")
            await ws.send(json.dumps({"type": "session.update", "model": self.model}))
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))  # start

            async def receive() -> None:
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg["type"] == "transcription.delta":
                        deltas.append((time.monotonic(), msg["delta"]))
                        new_text.set()
                    elif msg["type"] == "transcription.done":
                        break
                    elif msg["type"] == "error":
                        self.errors += 1
                        raise RuntimeError(f"vLLM realtime error: {msg}")
                done.set()

            receiver = asyncio.create_task(receive())
            seq, used, lagging, shown, last_end = 0, 0, False, "", 0.0

            def take(until: float | None) -> str:
                nonlocal used
                n = len(deltas) if until is None else sum(1 for t, _ in deltas if t <= until)
                # deltas are sub-word pieces; pieces without a leading space continue the last
                # word, so never cut a word in half at the cutoff
                while n < len(deltas) and deltas[n][1][:1] not in ("", " "):
                    n += 1
                text, used = "".join(d for _, d in deltas[used:n]), max(used, n)
                return " ".join(text.split())

            def commit(s, text: str) -> SegmentCommitted:
                now = time.monotonic()
                endpointing = (s.close_wall - s.speech_end_wall) * 1e3
                compute = (now - s.close_wall) * 1e3
                return SegmentCommitted(
                    **base,
                    seq=seq,
                    start_s=s.start_s,
                    end_s=s.end_s,
                    text=text,
                    language=None,
                    language_prob=None,
                    confidence=None,
                    asr_ms=compute,  # remote engine: no separate model time is visible
                    endpointing_ms=endpointing,
                    compute_ms=compute,
                    latency_ms=endpointing + compute,
                    forced_cut=s.forced,
                )

            async for frame, arrived, backlog in frames(audio):
                pcm = (np.clip(frame, -1, 1) * 32767).astype(np.int16).tobytes()
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm).decode(),
                        }
                    )
                )
                limit = self.high_water_s / 2 if lagging else self.high_water_s
                if (backlog > limit) != lagging:
                    lagging = not lagging
                    self.lag_events += lagging
                    yield StreamLagging(
                        **base, lagging=lagging, backlog_s=backlog, high_water_s=self.high_water_s
                    )
                closed = seg.push(frame, vad(frame), now=arrived)
                if closed:
                    cutoff = closed.close_wall + self.commit_grace_s
                    await asyncio.sleep(max(0.0, cutoff - time.monotonic()))
                    yield commit(closed, take(cutoff))
                    seq, shown, last_end = seq + 1, "", closed.end_s
                elif new_text.is_set() and seg.active and not lagging:
                    new_text.clear()
                    stable, unstable = split_last_word("".join(d for _, d in deltas[used:]))
                    pending = stable + "|" + unstable
                    if pending != shown:
                        shown = pending
                        yield SegmentPartial(
                            **base,
                            seq=seq,
                            start_s=seg.active_start_s,
                            end_s=seg.active_start_s + len(seg.active_audio) / SAMPLE_RATE,
                            stable_text=stable,  # append-only: complete words never change
                            unstable_text=unstable,  # last word may still be growing
                        )

            await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
            try:
                await asyncio.wait_for(done.wait(), self.done_timeout_s)
            finally:
                receiver.cancel()
            if closed := seg.flush():
                yield commit(closed, take(None))
            elif late := take(None):  # text that arrived after the last segment's grace window
                yield SegmentCommitted(
                    **base,
                    seq=seq,
                    start_s=last_end,
                    end_s=last_end,
                    text=late,
                    language=None,
                    language_prob=None,
                    confidence=None,
                    asr_ms=0.0,
                    endpointing_ms=None,
                    compute_ms=None,
                    latency_ms=None,
                )
