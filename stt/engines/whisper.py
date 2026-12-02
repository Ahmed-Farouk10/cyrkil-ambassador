"""Engine (a): Silero VAD segments -> faster-whisper, with LocalAgreement-2 partials."""

import asyncio
import glob
import math
import os
import sys
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np

from stt.agreement import local_agreement
from stt.engines import frames
from stt.events import SegmentCommitted, SegmentPartial
from stt.segmenter import SAMPLE_RATE, Segmenter, SegmenterConfig
from stt.vad import StreamingVAD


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
    ) -> None:
        self.model_name, self.device, self.compute_type = model, device, compute_type
        self.workers = workers
        self.segmenter_cfg = segmenter or SegmenterConfig()
        self.partial_every_s = partial_every_s
        self.hotwords = hotwords
        self.errors = 0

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
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        conf = sum(math.exp(s.avg_logprob) for s in segments) / len(segments) if segments else None
        return Hypothesis(
            text, info.language, info.language_probability, conf, (time.perf_counter() - t0) * 1e3
        )

    def warmup(self) -> None:
        """Load the model and run CUDA kernels once, so the first real segment isn't 20 s+."""
        self.transcribe(np.zeros(SAMPLE_RATE, np.float32), beam_size=1)

    def health(self) -> dict:
        return {
            "engine": self.name,
            "model_loaded": WhisperEngine._model is not None,
            "errors": self.errors,
        }

    async def stream_transcribe(
        self, audio: AsyncIterator[tuple[np.ndarray, float]], stream_id: str, speaker_id: str
    ) -> AsyncIterator[SegmentPartial | SegmentCommitted]:
        vad, seg = StreamingVAD(), Segmenter(self.segmenter_cfg)
        base = dict(stream_id=stream_id, speaker_id=speaker_id, engine=self.name)
        step = int(self.partial_every_s * SAMPLE_RATE)
        seq, prev_words, next_partial = 0, [], step
        partial: asyncio.Task | None = None  # at most one partial in flight per stream

        async for frame, arrived in frames(audio):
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
            if buf is not None and len(buf) >= next_partial and partial is None:
                next_partial = len(buf) + step
                start = seg.active_start_s
                partial = asyncio.create_task(self._partial_words(buf, start))
        if partial:
            partial.cancel()
        if closed := seg.flush():
            yield await self._commit(closed, seq, base)

    async def _partial_words(self, buf: np.ndarray, start_s: float) -> tuple[list[str], float]:
        hyp = await asyncio.to_thread(self.transcribe, buf, 1)  # greedy: partials are cheap
        return hyp.text.split(), start_s + len(buf) / SAMPLE_RATE

    async def _commit(self, s, seq: int, base: dict) -> SegmentCommitted:
        try:
            hyp = await asyncio.to_thread(self.transcribe, s.audio)
        except Exception:
            self.errors += 1
            raise
        now = time.monotonic()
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
            latency_ms=(now - s.speech_end_wall) * 1e3 if s.speech_end_wall else None,
            forced_cut=s.forced,
        )
