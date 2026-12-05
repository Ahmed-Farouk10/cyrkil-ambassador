"""WER, percentiles and flicker. Pure functions; normalization is stt.text.normalize."""

import numpy as np

from stt.agreement import retracted_words
from stt.text import normalize


def word_edits(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over words (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def wer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edits, reference words) after normalization. Corpus WER = sum(edits) / sum(words)."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    return word_edits(ref, hyp), len(ref)


def cer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """(character edits, reference characters) after normalization; spaces count as characters."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    return word_edits(list(ref), list(hyp)), len(ref)


def wer(reference: str, hypothesis: str) -> float:
    edits, n = wer_counts(reference, hypothesis)
    return edits / n if n else float(edits > 0)


def p50_p95(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return float(np.percentile(values, 50)), float(np.percentile(values, 95))


def flicker_counts(stable_history: list[str], final: str) -> tuple[int, int]:
    """(stable words later retracted, final words) for one segment."""
    hist = [normalize(s).split() for s in stable_history]
    fin = normalize(final).split()
    return retracted_words(hist, fin), len(fin)
