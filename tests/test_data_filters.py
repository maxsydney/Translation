from translator.data.filters import (
    digits_match,
    has_speaker_label,
    leakage_key,
    length_ratio_ok,
    reject_reason,
)


def test_leakage_key_ignores_case_punctuation_and_spacing():
    """If these differed, one sentence could land in train and in test."""
    assert leakage_key("Good morning.") == leakage_key("good  morning")
    assert leakage_key("Don't go!") == leakage_key("dont go")
    assert leakage_key("Good morning.") != leakage_key("Good evening.")


def test_digits_match():
    assert not digits_match("That was 387 days ago.", "Eso fue hace 187 días.")
    assert digits_match("It costs 1,000 euros.", "Cuesta 1.000 euros.")
    assert digits_match("It's 3.5 km.", "Son 3,5 km.")
    # Number written as a word on one side: a correct translation, keep it
    assert digits_match("I'll be there by 2:30.", "Estaré ahí a las dos y media.")


def test_speaker_label():
    assert has_speaker_label("Yeah, in some ways. SERENA:")
    assert not has_speaker_label("I said: go home.")
    assert not has_speaker_label("Meet me at 2:30.")


def test_length_ratio_allows_short_pairs_but_not_misaligned_ones():
    assert length_ratio_ok("Yes.", "Sí, señor.")
    assert not length_ratio_ok("No.", "No, no puedo hacerlo ahora mismo, lo siento.")


def test_reject_reason_keeps_a_normal_pair():
    assert reject_reason("Good morning.", "Buenos días.") is None
    assert reject_reason("Emily Dalrymple.", "Emily Dalrymple.") == "copy"
    assert reject_reason("Emily Dalrymple.", "Emily Dalrymple.", keep_copies=True) is None
    assert reject_reason("♪ La la la ♪", "♪ La la la ♪") == "markup"
