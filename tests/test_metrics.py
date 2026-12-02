import pytest

from eval.metrics import flicker_counts, p50_p95, wer, wer_counts, word_edits
from eval.run import FileResult, summarize


def test_word_edits_sub_del_ins():
    assert word_edits("a b c".split(), "a b c".split()) == 0
    assert word_edits("a b c".split(), "a x c".split()) == 1  # substitution
    assert word_edits("a b c".split(), "a c".split()) == 1  # deletion
    assert word_edits("a b c".split(), "a b c d".split()) == 1  # insertion
    assert word_edits([], "a b".split()) == 2


def test_wer_normalizes_case_punctuation_and_arabic():
    assert wer("Hello, World!", "hello world") == 0
    assert wer("أَهلاً بِكُمْ في ٢٠٢٦", "اهلا بكم في 2026") == 0  # tashkeel, alef, digits
    assert wer("the budget is approved", "the budget was approved") == 0.25
    assert wer_counts("", "") == (0, 0)


def test_wer_mixed_language():
    ref = "on se voit demain إن شاء الله at ten"
    assert wer(ref, "on se voit demain ان شاء الله at ten") == 0  # إ -> ا
    assert wer(ref, "on se voit demain at ten") == pytest.approx(3 / 9)


def test_percentiles():
    assert p50_p95([]) == (None, None)
    p50, p95 = p50_p95(list(range(1, 101)))
    assert p50 == pytest.approx(50.5) and p95 == pytest.approx(95.05)


def test_flicker_counts_retracted_stable_words():
    assert flicker_counts(["hello", "hello there"], "hello their friend") == (1, 3)
    assert flicker_counts([], "anything at all") == (0, 3)


def fr(lang, edits, words, synthetic=False, dialect=None, lat=(), det=()):
    return FileResult(
        audio="x", language=lang, dialect=dialect, synthetic=synthetic, reference="",
        hypothesis="", edits=edits, ref_words=words, retracted=0, final_words=words,
        endpointing_ms=[500.0] * len(lat), compute_ms=[v - 500 for v in lat],
        latency_ms=list(lat), detected=list(det),
    )  # fmt: skip


def test_summarize_is_corpus_level_per_group_and_flags_synthetic():
    rows = summarize(
        [
            fr("ar", 1, 10, dialect="egyptian", lat=[800, 900]),
            fr("ar", 3, 10, dialect="egyptian", lat=[1000]),
            fr("en", 0, 5, synthetic=True, lat=[700]),
            fr("mixed", 2, 8, lat=[900], det=["fr", "ar", "fr"]),
        ]
    )
    by = {r["group"]: r for r in rows}
    assert by["ar/egyptian"]["wer"] == pytest.approx(4 / 20)  # corpus, not mean of files
    assert by["ar/egyptian"]["latency_ms"]["p50"] == 900
    assert by["en"]["synthetic"] and not by["ar/egyptian"]["synthetic"]
    assert by["mixed"]["detected_languages"] == {"fr": 2, "ar": 1}
    assert by["ALL"]["wer"] == pytest.approx(6 / 33) and by["ALL"]["synthetic"]
    assert rows[-1]["group"] == "ALL"
