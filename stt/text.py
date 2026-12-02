"""Text normalization shared by the hallucination blocklist and the WER metric."""

import re
import unicodedata

_AR_DIACRITICS = re.compile("[ً-ْٰـ]")  # tashkeel, dagger alef, tatweel
_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩"  # Eastern Arabic
    "۰۱۲۳۴۵۶۷۸۹",  # Persian/Urdu
    "01234567890123456789",
)
_ALEF = str.maketrans("أإآٱ", "اااا")  # أإآٱ -> ا


def normalize(text: str) -> str:
    """NFKC (folds Arabic presentation forms), lowercase, format chars removed,
    punctuation/symbols -> space, Arabic tashkeel/tatweel removed, alef forms and Eastern
    Arabic digits unified. Ya/alef maqsura and ta marbuta are kept: they distinguish words."""
    text = unicodedata.normalize("NFKC", text).lower().translate(_DIGITS).translate(_ALEF)
    text = _AR_DIACRITICS.sub("", text)
    # invisible format chars (RLM/LRM, ZWJ/ZWNJ, BOM) vanish; punctuation/symbols become spaces
    text = "".join(
        "" if (cat := unicodedata.category(c)) == "Cf" else " " if cat[0] in "PS" else c
        for c in text
    )
    return " ".join(text.split())
