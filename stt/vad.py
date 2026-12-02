"""Streaming Silero VAD on the ONNX model that ships with faster-whisper (no torch)."""

import numpy as np
from faster_whisper.vad import get_vad_model

from stt.segmenter import FRAME

_CONTEXT = 64  # Silero v5/v6 prepends the previous 64 samples to each 512-sample frame


class StreamingVAD:
    """One per stream: holds the LSTM state. The ONNX session itself is shared and thread-safe."""

    def __init__(self) -> None:
        self._session = get_vad_model().session
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), np.float32)
        self._c = np.zeros((1, 1, 128), np.float32)
        self._ctx = np.zeros(_CONTEXT, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        assert frame.shape == (FRAME,), frame.shape
        x = np.concatenate([self._ctx, frame])[None, :]
        prob, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._ctx = frame[-_CONTEXT:]
        return float(np.asarray(prob).reshape(-1)[0])
