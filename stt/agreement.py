"""LocalAgreement-2 and the flicker measure built on it."""

import itertools


def common_prefix_len(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def local_agreement(prev: list[str], cur: list[str]) -> tuple[list[str], list[str]]:
    """Split the current hypothesis into (stable, unstable): stable = prefix both agree on."""
    n = common_prefix_len(prev, cur)
    return cur[:n], cur[n:]


def retracted_words(stable_history: list[list[str]], final: list[str]) -> int:
    """How many words already shown as stable were later changed (incl. by the final text)."""
    seq = [*stable_history, final]
    return sum(len(a) - common_prefix_len(a, b) for a, b in itertools.pairwise(seq))
