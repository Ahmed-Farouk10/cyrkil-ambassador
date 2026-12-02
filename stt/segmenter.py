"""VAD-probability -> speech segments. Pure state machine: no model, no I/O, fully testable."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16_000
FRAME = 512  # Silero VAD frame at 16 kHz = 32 ms
FRAME_S = FRAME / SAMPLE_RATE


@dataclass(frozen=True)
class SegmenterConfig:
    threshold: float = 0.5  # prob >= threshold starts speech
    neg_threshold: float = 0.35  # prob < neg_threshold counts as silence; in between keeps state
    min_silence_ms: int = 500  # trailing silence that ends a segment (endpointing delay)
    speech_pad_ms: int = 100  # audio kept before onset and after the last speech frame
    min_speech_ms: int = 250  # segments with less speech than this are dropped
    max_segment_s: float = 15.0  # forced cut so latency stays bounded


@dataclass
class Segment:
    start_s: float  # audio time of first kept sample
    end_s: float  # audio time just after the last kept sample
    speech_end_s: float  # audio time where the last non-silent frame ends
    speech_end_wall: float | None  # wall clock when that frame was pushed (for latency)
    close_wall: float | None  # wall clock of the frame that closed the segment
    audio: np.ndarray = field(repr=False)
    forced: bool = False  # cut by max_segment_s; speech continues in the next segment


def _frames(ms: float) -> int:
    return max(1, round(ms / 1000 / FRAME_S))


class Segmenter:
    def __init__(self, cfg: SegmenterConfig | None = None) -> None:
        self.cfg = cfg or SegmenterConfig()
        self._pad = _frames(self.cfg.speech_pad_ms)
        self._min_silence = _frames(self.cfg.min_silence_ms)
        self._min_speech = _frames(self.cfg.min_speech_ms)
        self._max = _frames(self.cfg.max_segment_s * 1000)
        self._n = 0  # frames pushed so far
        self._now: float | None = None
        self._preroll: deque[np.ndarray] = deque(maxlen=self._pad)
        self.active = False
        self._reset_segment(start_frame=0)

    def _reset_segment(self, start_frame: int) -> None:
        self._buf: list[np.ndarray] = []
        self._start = start_frame
        self._silence = 0  # trailing silent frames in _buf
        self._speech = 0  # non-silent frames in _buf
        self._speech_end_wall: float | None = None

    @property
    def active_start_s(self) -> float:
        return self._start * FRAME_S

    @property
    def active_audio(self) -> np.ndarray | None:
        """Audio of the segment in progress, for partial hypotheses."""
        return np.concatenate(self._buf) if self._buf else None

    def push(self, frame: np.ndarray, prob: float, now: float | None = None) -> Segment | None:
        """Feed one FRAME-sample float32 frame and its VAD probability; maybe return a segment."""
        assert frame.shape == (FRAME,), frame.shape
        self._n += 1
        self._now = now
        if not self.active:
            if prob < self.cfg.threshold:
                self._preroll.append(frame)
                return None
            self.active = True
            self._reset_segment(start_frame=self._n - 1 - len(self._preroll))
            self._buf.extend(self._preroll)
            self._preroll.clear()

        self._buf.append(frame)
        if prob < self.cfg.neg_threshold:
            self._silence += 1
        else:
            self._silence = 0
            self._speech += 1
            self._speech_end_wall = now

        if self._silence >= self._min_silence:
            return self._close(forced=False)
        if len(self._buf) >= self._max:
            return self._close(forced=True)
        return None

    def flush(self) -> Segment | None:
        """End of stream: close the open segment, if any."""
        return self._close(forced=False) if self.active and self._buf else None

    def _close(self, forced: bool) -> Segment | None:
        keep = len(self._buf) - max(0, self._silence - self._pad)
        seg = Segment(
            start_s=self._start * FRAME_S,
            end_s=(self._start + keep) * FRAME_S,
            speech_end_s=(self._start + len(self._buf) - self._silence) * FRAME_S,
            speech_end_wall=self._speech_end_wall,
            close_wall=self._now,
            audio=np.concatenate(self._buf[:keep]),
            forced=forced,
        )
        enough = self._speech >= self._min_speech
        self.active = forced  # a forced cut stays in speech; the next frame continues it
        self._reset_segment(start_frame=self._n)
        return seg if enough else None
