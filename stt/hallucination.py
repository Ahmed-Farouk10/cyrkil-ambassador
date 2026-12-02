"""Whisper hallucination guards, applied to each Whisper sub-segment before it reaches anyone."""

from dataclasses import dataclass

from stt.text import normalize


@dataclass(frozen=True)
class GuardConfig:
    no_speech_prob_max: float = 0.6  # above: Whisper itself thinks there was no speech
    compression_ratio_max: float = 2.4  # above: repetition loop ("the the the ...")
    # Courtesy phrases ("Thank you.", "Merci.") are also said for real in meetings, so they're
    # dropped only below this confidence; subtitle credits are always dropped.
    blocklist_low_conf_max: float = 0.6


ALWAYS, LOW_CONF = "always", "low_conf"

_RAW_BLOCKLIST = {
    "en": {
        "Thanks for watching!": ALWAYS,
        "Thank you for watching.": ALWAYS,
        "Please subscribe to my channel.": ALWAYS,
        "Subtitles by the Amara.org community": ALWAYS,
        "Thank you.": LOW_CONF,
        "You": LOW_CONF,
        "Bye.": LOW_CONF,
    },
    "fr": {
        "Sous-titrage ST' 501": ALWAYS,
        "Sous-titres réalisés par la communauté d'Amara.org": ALWAYS,
        "Merci d'avoir regardé cette vidéo !": ALWAYS,
        "Abonnez-vous !": ALWAYS,
        "Merci.": LOW_CONF,
        "Merci beaucoup.": LOW_CONF,
    },
    "ar": {
        "ترجمة نانسي قنقر": ALWAYS,
        "اشتركوا في القناة": ALWAYS,
        "شكرا للمشاهدة": ALWAYS,
        "شكراً لكم على المشاهدة": ALWAYS,
        "شكرا": LOW_CONF,
    },
}
BLOCKLIST = {
    lang: {normalize(p): tier for p, tier in phrases.items()}
    for lang, phrases in _RAW_BLOCKLIST.items()
}


def drop_reason(
    text: str,
    language: str | None,
    no_speech_prob: float,
    compression_ratio: float,
    confidence: float,
    cfg: GuardConfig,
) -> str | None:
    """Why this Whisper segment should be dropped, or None to keep it."""
    if no_speech_prob > cfg.no_speech_prob_max:
        return f"no_speech_prob={no_speech_prob:.2f}"
    if compression_ratio > cfg.compression_ratio_max:
        return f"compression_ratio={compression_ratio:.2f}"
    tier = BLOCKLIST.get(language or "", {}).get(normalize(text))
    if tier == ALWAYS or (tier == LOW_CONF and confidence < cfg.blocklist_low_conf_max):
        return f"blocklist[{language}/{tier}] conf={confidence:.2f}"
    return None
