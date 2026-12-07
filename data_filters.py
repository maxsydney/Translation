"""
Pure text functions used by data/prepare_data.py to clean and split parallel data.

They are kept out of the script so they can be imported and unit tested.
"""

import re
import unicodedata
from collections import Counter

# Song notes, [sound cues], {braces} and <html tags>
_MARKUP = re.compile(r"[♪♫\[\]{}]|<[^>]*>")
# "SERENA:" or "TEACHER:", a speaker label that leaked in from a neighbouring subtitle line
_SPEAKER = re.compile(r"(?<![A-Za-z])[A-Z]{2,}:")
_DIGITS = re.compile(r"\d+")
# A "." or "," between digits and followed by exactly 3 more is a thousands separator
_THOUSANDS = re.compile(r"(?<=\d)[.,](?=\d{3}(?!\d))")
_NOT_KEY_CHARS = re.compile(r"[^\w\s]")

# Names of the reasons reject_reason() can return, in the order they are checked
REASONS = [
    "empty",
    "no letters",
    "markup",
    "speaker label",
    "too long",
    "length ratio",
    "digits differ",
    "copy",
]


def normalize_text(s: str) -> str:
    """NFC-normalize and strip, as the Tatoeba preparation did."""
    return unicodedata.normalize("NFC", s).strip()


def leakage_key(en: str) -> str:
    """
    The identity of an English sentence for splitting and leak checks.
        - Ignores case, punctuation and extra whitespace, so "Good morning." and
          "good morning" are the same sentence and can't land in different splits
    """
    s = unicodedata.normalize("NFKC", en).casefold()
    s = _NOT_KEY_CHARS.sub("", s)
    return " ".join(s.split())


def has_letters(s: str) -> bool:
    return any(c.isalpha() for c in s)


def has_markup(s: str) -> bool:
    return _MARKUP.search(s) is not None


def has_speaker_label(s: str) -> bool:
    return _SPEAKER.search(s) is not None


def digits_match(en: str, es: str) -> bool:
    """
    False if both sides contain digits and the numbers differ. A mismatch ("387 days" vs
    "187 días") almost always means a misaligned or wrong translation.
        - If only one side has digits, the other usually writes the number as a word
          ("10 days" vs "diez días", "2:30" vs "dos y media"), so that's not a mismatch
        - Thousands separators are removed first, so "1,000" and "1.000" match.
          "3.5" and "3,5" match without any help, as they split into the same digit runs
        - Still rejects a few good pairs that convert a number ("6 p.m." vs "18 horas")
    """
    def numbers(s: str) -> Counter:
        return Counter(_DIGITS.findall(_THOUSANDS.sub("", s)))

    en_numbers, es_numbers = numbers(en), numbers(es)
    if not en_numbers or not es_numbers:
        return True
    return en_numbers == es_numbers


def length_ratio_ok(en: str, es: str, max_ratio: float = 3.0, slack: int = 5) -> bool:
    """
    True if neither side is wildly longer than the other.
        - The longer side may be max_ratio times the shorter one plus slack characters,
          so very short sentences ("Yes." vs "Sí, señor.") aren't judged by a noisy ratio
    """
    short, long = sorted((len(en), len(es)))
    return long <= max_ratio * short + slack


def is_copy(en: str, es: str) -> bool:
    """True if the Spanish side is the English side again (names, interjections...)."""
    return en.casefold() == es.casefold()


def reject_reason(
    en: str,
    es: str,
    max_chars: int = 200,
    max_ratio: float = 3.0,
    keep_copies: bool = False,
) -> str | None:
    """
    Run every content filter on a normalized pair, in the order of REASONS.
    Returns the name of the first filter that rejects the pair, or None to keep it.
    """
    if not en or not es:
        return "empty"
    if not (has_letters(en) and has_letters(es)):
        return "no letters"
    if has_markup(en) or has_markup(es):
        return "markup"
    if has_speaker_label(en) or has_speaker_label(es):
        return "speaker label"
    if len(en) > max_chars or len(es) > max_chars:
        return "too long"
    if not length_ratio_ok(en, es, max_ratio):
        return "length ratio"
    if not digits_match(en, es):
        return "digits differ"
    if not keep_copies and is_copy(en, es):
        return "copy"
    return None
