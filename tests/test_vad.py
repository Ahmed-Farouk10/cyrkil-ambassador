import numpy as np
from faster_whisper.vad import get_vad_model

from stt.vad import StreamingVAD


def test_streaming_vad_matches_faster_whisper_batch_vad():
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 3) / 16000
    a = 0.3 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t))
    a = (a + 0.05 * rng.standard_normal(t.size)).astype(np.float32)[: 93 * 512]
    ref = get_vad_model()(a).reshape(-1)
    vad = StreamingVAD()
    ours = np.array([vad(f) for f in a.reshape(-1, 512)])
    np.testing.assert_allclose(ours, ref, atol=1e-6)
