"""The Arabic blocklist checked at the codepoint level, independent of how a terminal or
editor renders right-to-left text. Strings are built from hex so the test can't be fooled."""

import unicodedata

from stt.hallucination import BLOCKLIST, GuardConfig, drop_reason
from stt.text import normalize


def cp(hexes: str) -> str:
    return "".join(chr(int(h, 16)) for h in hexes.split())


# "ترجمة نانسي قنقر" in logical (reading) order: ta-ra-jim-mim-ta marbuta, ...
NANCY = cp("062A 0631 062C 0645 0629 0020 0646 0627 0646 0633 064A 0020 0642 0646 0642 0631")


def test_stored_key_is_logical_order_nfc_and_normalized():
    assert NANCY in BLOCKLIST["ar"]
    for key in BLOCKLIST["ar"]:
        assert unicodedata.is_normalized("NFC", key)
        assert normalize(key) == key  # keys are stored exactly as the engine compares them
        assert not any(unicodedata.category(c) == "Cf" for c in key)  # no hidden bidi marks


def test_engine_comparison_matches_variants_of_the_phrase():
    def dropped(text):
        return drop_reason(text, "ar", 0.0, 1.2, 0.99, GuardConfig()) is not None

    assert dropped(NANCY)
    rest = " 0020 0646 0627 0646 0633 064A 0020 0642 0646 0642 0631"  # " نانسي قنقر"
    # with tashkeel (fatha on ta, sukun on ra) and a trailing full stop
    assert dropped(cp("062A 064E 0631 0652 062C 0645 0629" + rest + " 002E"))
    # Arabic presentation forms (copy-pasted from PDFs): NFKC folds them to base letters
    assert dropped(cp("FE97 FEAE FE9F FEE4 FE93" + rest))
    # with a right-to-left mark around it (common in subtitle files)
    assert dropped(cp("200F") + NANCY + cp("200F"))


def test_visual_order_reversal_does_not_match():
    reversed_visual = NANCY[::-1]
    assert normalize(reversed_visual) not in BLOCKLIST["ar"]
