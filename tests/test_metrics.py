import pytest

from eval.metrics import flicker_counts, p50_p95, wer, wer_counts, word_edits
from eval.public import sample_fleurs_rows
from eval.run import FileResult, summarize, tier_of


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


def fr(lang, edits, words, tier="public-benchmark", dialect=None, lat=(), det=()):
    return FileResult(
        audio="x", language=lang, dialect=dialect, tier=tier, reference="",
        hypothesis="", edits=edits, ref_words=words, retracted=0, final_words=words,
        endpointing_ms=[500.0] * len(lat), compute_ms=[v - 500 for v in lat],
        latency_ms=list(lat), detected=list(det),
    )  # fmt: skip


def test_summarize_is_corpus_level_per_group_and_keeps_tiers_apart():
    rows = summarize(
        [
            fr("ar", 1, 10, dialect="egyptian", lat=[800, 900]),
            fr("ar", 3, 10, dialect="egyptian", lat=[1000]),
            fr("en", 0, 5, tier="synthetic", lat=[700]),
            fr("mixed", 2, 8, lat=[900], det=["fr", "ar", "fr"]),
        ]
    )
    by = {(r["tier"], r["group"]): r for r in rows}
    pub = "public-benchmark"
    assert by[(pub, "ar/egyptian")]["wer"] == pytest.approx(4 / 20)  # corpus, not file mean
    assert by[(pub, "ar/egyptian")]["latency_ms"]["p50"] == 900
    assert by[(pub, "mixed")]["detected_languages"] == {"fr": 2, "ar": 1}
    assert by[(pub, "ALL")]["wer"] == pytest.approx(6 / 28)  # synthetic not pooled in
    assert by[("synthetic", "ALL")]["ref_words"] == 5
    assert [r["tier"] for r in rows] == [pub] * 3 + ["synthetic"] * 2  # tier order, ALL last


def test_tier_validation():
    assert tier_of({"synthetic": True}) == "synthetic"
    assert tier_of({"tier": "cyrkil-recorded"}) == "cyrkil-recorded"
    with pytest.raises(ValueError):
        tier_of({"audio": "x.wav"})  # no silent default: every clip must say where it's from


def test_fleurs_sampling_is_reproducible_and_one_per_sentence():
    rows = [[str(i // 2), f"{i}.wav", "t", "t", "", str(16000 * 60), "M"] for i in range(40)]
    a, b = sample_fleurs_rows(rows, 5, seed=13), sample_fleurs_rows(list(reversed(rows)), 5, 13)
    assert a == b and len(a) == 5  # 1 min each; tsv order does not matter
    assert len({r[0] for r in a}) == 5  # distinct sentences
    assert sample_fleurs_rows(rows, 5, seed=14) != a
