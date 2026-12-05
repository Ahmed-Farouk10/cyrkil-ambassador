"""Engine (a): Silero VAD segments -> faster-whisper, with LocalAgreement-2 partials."""

import asyncio
import glob
import logging
import math
import os
import sys
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np

from stt.agreement import local_agreement
from stt.engines import AudioItem, frames
from stt.events import SegmentCommitted, SegmentPartial, StreamLagging
from stt.hallucination import GuardConfig, drop_reason
from stt.segmenter import SAMPLE_RATE, Segmenter, SegmenterConfig
from stt.vad import StreamingVAD

log = logging.getLogger("wakeel.stt")


def _add_cuda_dlls() -> None:
    # Windows: CTranslate2 finds cuBLAS/cuDNN from the nvidia-* wheels only if they are on the path
    if sys.platform != "win32":
        return
    for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


@dataclass
class Hypothesis:
    text: str
    language: str | None
    language_prob: float | None
    confidence: float | None
    asr_ms: float
    dropped: list[str]


class WhisperEngine:
    name = "whisper"
    _model = None
    _lock = threading.Lock()

    def __init__(
        self,
        model: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "int8",
        workers: int = 2,
        segmenter: SegmenterConfig | None = None,
        partial_every_s: float = 1.0,
        hotwords: str | None = None,
        guards: GuardConfig | None = None,
        high_water_s: float = 3.0,
    ) -> None:
        self.model_name, self.device, self.compute_type = model, device, compute_type
        self.workers = workers
        self.segmenter_cfg = segmenter or SegmenterConfig()
        self.partial_every_s = partial_every_s
        self.hotwords = hotwords
        self.guards = guards or GuardConfig()
        self.high_water_s = high_water_s
        self.errors = 0
        self.lag_events = 0

    def _get_model(self):
        # one model shared by all streams; num_workers lets two transcribe() calls run in parallel
        with WhisperEngine._lock:
            if WhisperEngine._model is None:
                _add_cuda_dlls()
                from faster_whisper import WhisperModel

                WhisperEngine._model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    num_workers=self.workers,
                )
            return WhisperEngine._model

    def transcribe(self, audio: np.ndarray, beam_size: int = 5) -> Hypothesis:
        t0 = time.perf_counter()
        segments, info = self._get_model().transcribe(
            audio,
            beam_size=beam_size,
            vad_filter=False,  # already segmented by our VAD
            condition_on_previous_text=False,
            hotwords=self.hotwords,
        )
        kept, dropped = [], []
        for s in segments:
            conf = math.exp(s.avg_logprob)
            reason = drop_reason(
                s.text, info.language, s.no_speech_prob, s.compression_ratio, conf, self.guards
            )
            if reason:
                dropped.append(f"{reason}: {s.text.strip()!r}")
            else:
                kept.append((s.text.strip(), conf))
        return Hypothesis(
            text=" ".join(t for t, _ in kept).strip(),
            language=info.language,
            language_prob=info.language_probability,
            confidence=sum(c for _, c in kept) / len(kept) if kept else None,
            asr_ms=(time.perf_counter() - t0) * 1e3,
            dropped=dropped,
        )

    def warmup(self) -> None:
        """Load the model and run CUDA kernels once, so the first real segment isn't 20 s+."""
        self.transcribe(np.zeros(SAMPLE_RATE, np.float32), beam_size=1)

    def health(self) -> dict:
        return {
            "engine": self.name,
            "model_loaded": WhisperEngine._model is not None,
            "errors": self.errors,
            "lag_events": self.lag_events,
        }

    async def stream_transcribe(
        self, audio: AsyncIterator[AudioItem], stream_id: str, speaker_id: str
    ) -> AsyncIterator[SegmentPartial | SegmentCommitted | StreamLagging]:
        vad, seg = StreamingVAD(), Segmenter(self.segmenter_cfg)
        base = dict(stream_id=stream_id, speaker_id=speaker_id, engine=self.name)
        step = int(self.partial_every_s * SAMPLE_RATE)
        seq, prev_words, next_partial = 0, [], step
        partial: asyncio.Task | None = None  # at most one partial in flight per stream
        lagging = False

        try:
            async for frame, arrived, backlog in frames(audio):
                # over the high-water mark: shed partials (never audio) until half of it has drained
                limit = self.high_water_s / 2 if lagging else self.high_water_s
                if (backlog > limit) != lagging:
                    lagging = not lagging
                    self.lag_events += lagging
                    yield StreamLagging(
                        **base, lagging=lagging, backlog_s=backlog, high_water_s=self.high_water_s
                    )
                if partial and partial.done() and lagging:
                    partial = None  # shed: a stale partial is worse than none while catching up
                if partial and partial.done():
                    words, end_s = partial.result()
                    partial = None
                    stable, unstable = local_agreement(prev_words, words)
                    prev_words = words
                    yield SegmentPartial(
                        **base,
                        seq=seq,
                        start_s=seg.active_start_s,
                        end_s=end_s,
                        stable_text=" ".join(stable),
                        unstable_text=" ".join(unstable),
                    )
                closed = seg.push(frame, vad(frame), now=arrived)
                if closed:
                    if partial:
                        partial.cancel()  # its hypothesis belongs to the segment being closed
                        partial = None
                    # shortcut: final ASR runs inline, so this stream's VAD waits meanwhile
                    # (audio queues upstream, none lost); move to a task if latency suffers
                    yield await self._commit(closed, seq, base)
                    seq, prev_words, next_partial = seq + 1, [], step
                    continue
                buf = seg.active_audio
                if buf is not None and len(buf) >= next_partial and partial is None and not lagging:
                    next_partial = len(buf) + step
                    start = seg.active_start_s
                    partial = asyncio.create_task(self._partial_words(buf, start))
            if partial:
                partial.cancel()
            if closed := seg.flush():
                yield await self._commit(closed, seq, base)
        finally:  # also runs on aclose(): a dropped client must not leak its in-flight partial
            if partial:
                partial.cancel()

    async def _partial_words(self, buf: np.ndarray, start_s: float) -> tuple[list[str], float]:
        hyp = await asyncio.to_thread(self.transcribe, buf, 1)  # greedy: partials are cheap
        return hyp.text.split(), start_s + len(buf) / SAMPLE_RATE  # dropped parts never shown

    async def _commit(self, s, seq: int, base: dict) -> SegmentCommitted:
        try:
            hyp = await asyncio.to_thread(self.transcribe, s.audio)
        except Exception:
            self.errors += 1
            raise
        now = time.monotonic()
        for d in hyp.dropped:
            log.warning("dropped %s #%d: %s", base["stream_id"], seq, d)
        endpointing = _ms(s.close_wall, s.speech_end_wall)
        compute = _ms(now, s.close_wall)
        return SegmentCommitted(
            **base,
            seq=seq,
            start_s=s.start_s,
            end_s=s.end_s,
            text=hyp.text,
            language=hyp.language,
            language_prob=hyp.language_prob,
            confidence=hyp.confidence,
            asr_ms=hyp.asr_ms,
            endpointing_ms=endpointing,
            compute_ms=compute,
            latency_ms=endpointing + compute
            if endpointing is not None and compute is not None
            else None,
            forced_cut=s.forced,
            dropped=hyp.dropped,
        )


def _ms(later: float | None, earlier: float | None) -> float | None:
    return (later - earlier) * 1e3 if later is not None and earlier is not None else None
