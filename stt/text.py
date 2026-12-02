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
    """Lowercase, punctuation/symbols -> space, Arabic tashkeel/tatweel removed, alef forms
    and Eastern Arabic digits unified. ى/ة are kept: they distinguish real words."""
    text = unicodedata.normalize("NFKC", text).lower().translate(_DIGITS).translate(_ALEF)
    text = _AR_DIACRITICS.sub("", text)
    text = "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in text)
    return " ".join(text.split())
