import asyncio

import numpy as np
import pytest

from stt.engines import whisper
from stt.engines.whisper import Hypothesis, WhisperEngine
from stt.intake import Intake
from stt.segmenter import SegmenterConfig

SR = 16000


class EnergyVAD:
    def __call__(self, frame):
        return 1.0 if np.sqrt(np.mean(frame**2)) > 0.01 else 0.0


def test_intake_is_lossless_and_measures_backlog():
    async def go():
        intake = Intake()
        for _ in range(3):
            intake.put(np.zeros(SR, np.float32), arrived=1.0)
        intake.close()
        assert intake.backlog_s == 3.0
        return [(len(c), b) async for c, _, b in intake], intake.max_backlog_s

    items, peak = asyncio.run(go())
    assert items == [(SR, 2.0), (SR, 1.0), (SR, 0.0)]
    assert peak == 3.0


async def _inline(
    fn, *args
):  # run the fake model inline: partial timing must not depend on threads
    return fn(*args)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(whisper, "StreamingVAD", EnergyVAD)
    monkeypatch.setattr(whisper.asyncio, "to_thread", _inline)
    monkeypatch.setattr(
        WhisperEngine,
        "transcribe",
        lambda self, a, beam_size=5: Hypothesis("x y z", "en", 1, 1, 1, []),
    )
    return WhisperEngine(
        segmenter=SegmenterConfig(min_silence_ms=300), partial_every_s=0.2, high_water_s=3.0
    )


def run(engine, backlog_of):
    """5 s of audio: tone from 0.5 to 3.5 s; arrival clock = audio clock (simulated real time)."""
    t = np.arange(SR * 5) / SR
    audio = np.where((t > 0.5) & (t < 3.5), 0.3 * np.sin(2 * np.pi * 220 * t), 0).astype(np.float32)

    async def items():
        for i in range(0, len(audio), 320):
            await asyncio.sleep(0)  # let partial tasks finish
            yield audio[i : i + 320], 1000.0 + i / SR, backlog_of(i / SR)

    async def go():
        return [e async for e in engine.stream_transcribe(items(), "s", "s")]

    return asyncio.run(go())


def test_lagging_pauses_partials_and_never_drops_audio(engine):
    events = run(engine, lambda t: 5.0 if 1.5 <= t < 2.5 else 0.0)
    kinds = [e.type for e in events]
    lag_on, lag_off = (
        kinds.index("stream_lagging"),
        len(kinds) - 1 - kinds[::-1].index("stream_lagging"),
    )
    assert events[lag_on].lagging and not events[lag_off].lagging
    assert "segment_partial" not in kinds[lag_on:lag_off]  # no partials while lagging
    assert "segment_partial" in kinds[:lag_on] and "segment_partial" in kinds[lag_off:]
    (c,) = [e for e in events if e.type == "segment_committed"]
    assert c.start_s == pytest.approx(0.4, abs=0.04) and c.end_s == pytest.approx(3.6, abs=0.04)


def test_latency_is_split_into_endpointing_and_compute(engine):
    (c,) = [e for e in run(engine, lambda t: 0.0) if e.type == "segment_committed"]
    assert c.endpointing_ms == pytest.approx(300, abs=40)  # the VAD silence wait
    assert c.latency_ms == pytest.approx(c.endpointing_ms + c.compute_ms)
