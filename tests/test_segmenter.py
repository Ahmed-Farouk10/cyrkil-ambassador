import itertools

import numpy as np
import pytest

from stt.segmenter import FRAME, FRAME_S, Segmenter, SegmenterConfig

CFG = SegmenterConfig(
    min_silence_ms=320, speech_pad_ms=64, min_speech_ms=96, max_segment_s=100 * FRAME_S
)


def run(probs, cfg=CFG, flush=True):
    seg = Segmenter(cfg)
    out = []
    for i, p in enumerate(probs):
        # frame value = its index, so we can check which frames a segment kept
        s = seg.push(np.full(FRAME, i, np.float32), p, now=float(i))
        if s:
            out.append(s)
    if flush and (s := seg.flush()):
        out.append(s)
    return out


def kept_frames(s):
    return sorted({int(v) for v in s.audio[::FRAME]})


def test_silence_only_yields_nothing():
    assert run([0.0] * 50) == []


def test_one_utterance_with_padding_and_endpoint():
    # 10 silence, 10 speech (frames 10..19), 20 silence. pad=2 frames, min_silence=10 frames
    (s,) = run([0.0] * 10 + [0.9] * 10 + [0.0] * 20)
    assert kept_frames(s) == list(range(8, 22))  # 2 pre-roll + speech + 2 trailing pad
    assert s.start_s == pytest.approx(8 * FRAME_S)
    assert s.speech_end_s == pytest.approx(20 * FRAME_S)
    assert s.speech_end_wall == 19.0  # wall time of the last speech frame
    assert not s.forced


def test_segment_closes_only_after_min_silence():
    seg = Segmenter(CFG)
    frame = np.zeros(FRAME, np.float32)
    for _ in range(5):
        seg.push(frame, 0.9)
    results = [seg.push(frame, 0.0) for _ in range(10)]
    assert results[:9] == [None] * 9 and results[9] is not None


def test_short_pause_does_not_split():
    (s,) = run([0.9] * 5 + [0.0] * 5 + [0.9] * 5 + [0.0] * 20)
    assert s.speech_end_s == pytest.approx(15 * FRAME_S)


def test_hysteresis_middle_probs_keep_speech_going():
    # 0.4 is between neg_threshold and threshold: neither starts nor ends speech
    assert run([0.4] * 30) == []
    (s,) = run([0.9] * 3 + [0.4] * 20 + [0.0] * 20)
    assert s.speech_end_s == pytest.approx(23 * FRAME_S)


def test_blips_shorter_than_min_speech_are_dropped():
    assert run([0.0] * 5 + [0.9] * 2 + [0.0] * 20) == []


def test_max_segment_forces_cut_and_continues_without_gap():
    cfg = SegmenterConfig(min_silence_ms=320, speech_pad_ms=64, min_speech_ms=96, max_segment_s=1.0)
    segs = run([0.9] * 70 + [0.0] * 20, cfg)  # 1 s = 31 frames
    assert [s.forced for s in segs] == [True, True, False]
    for a, b in itertools.pairwise(segs):
        assert b.start_s == pytest.approx(a.end_s)  # no audio lost between cuts
    assert sum(len(s.audio) for s in segs) == (70 + 2) * FRAME


def test_flush_closes_open_segment():
    (s,) = run([0.0] * 3 + [0.9] * 10)
    assert s.speech_end_s == pytest.approx(13 * FRAME_S)


def test_two_utterances():
    segs = run(([0.9] * 10 + [0.0] * 15) * 2)
    assert len(segs) == 2
    assert segs[1].start_s > segs[0].end_s
