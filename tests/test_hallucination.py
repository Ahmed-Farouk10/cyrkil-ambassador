from types import SimpleNamespace

import numpy as np

from stt.engines.whisper import WhisperEngine
from stt.hallucination import GuardConfig, drop_reason
from stt.text import normalize

CFG = GuardConfig()


def reason(text, lang="en", nsp=0.0, cr=1.2, conf=0.9):
    return drop_reason(text, lang, nsp, cr, conf, CFG)


def test_normal_speech_is_kept():
    assert reason("We can deliver the pilot in March.") is None


def test_no_speech_and_repetition_are_dropped():
    assert reason("Hello.", nsp=0.8).startswith("no_speech_prob")
    assert reason("the the the the the", cr=3.1).startswith("compression_ratio")


def test_subtitle_credits_always_dropped_even_when_confident():
    assert "always" in reason("ترجمة نانسي قنقر", "ar", conf=0.95)
    # tashkeel / punctuation variants still match
    assert "always" in reason("تَرجمة: نانسي قنقر.", "ar", conf=0.95)
    assert "always" in reason("Sous-titrage ST' 501", "fr", conf=0.95)


def test_courtesy_phrases_dropped_only_when_low_confidence():
    assert reason("Thank you.", conf=0.4) is not None
    assert reason("Thank you.", conf=0.9) is None  # a real "thank you" in a meeting
    assert reason("Merci.", "fr", conf=0.3) is not None
    assert reason("Merci.", "fr", conf=0.95) is None


def test_blocklist_is_per_language():
    assert reason("Merci.", "en", conf=0.1) is None


def test_normalize_arabic_and_digits():
    assert normalize("أَهلاً، إِلى ٣ آلاف!") == "اهلا الى 3 الاف"


def test_engine_removes_dropped_parts_and_reports_why(monkeypatch):
    seg = lambda text, nsp=0.0, cr=1.2, lp=-0.1: SimpleNamespace(  # noqa: E731
        text=text, no_speech_prob=nsp, compression_ratio=cr, avg_logprob=lp
    )
    fake_model = SimpleNamespace(
        transcribe=lambda audio, **kw: (
            [seg(" Budget is approved."), seg(" Thanks for watching!"), seg(" um", nsp=0.9)],
            SimpleNamespace(language="en", language_probability=0.97),
        )
    )
    eng = WhisperEngine()
    monkeypatch.setattr(eng, "_get_model", lambda: fake_model)
    hyp = eng.transcribe(np.zeros(16000, np.float32))
    assert hyp.text == "Budget is approved."
    assert len(hyp.dropped) == 2
    assert hyp.dropped[0].startswith("blocklist[en/always]")
    assert hyp.dropped[1].startswith("no_speech_prob")
    assert abs(hyp.confidence - np.exp(-0.1)) < 1e-9  # only kept parts count
