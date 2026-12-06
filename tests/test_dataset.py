import random

import pytest
from translator.dataset import corrupt_english

SENTENCES = ["Good morning.", "Are you coming?", "Stop!", "I like Tom.", "Go."]
SEEDS = range(200)


def test_only_case_and_final_period_change():
    """Corruption must never alter the words themselves, or the Spanish target
    would no longer be a correct translation of the input."""
    for s in SENTENCES:
        for seed in SEEDS:
            out = corrupt_english(s, random.Random(seed))
            assert out.lower().rstrip(".") == s.lower().rstrip(".")


def test_same_seed_gives_same_output():
    for s in SENTENCES:
        assert corrupt_english(s, random.Random(7)) == corrupt_english(s, random.Random(7))


def test_every_corruption_kind_is_reachable():
    """Each kind must actually change the string. A kind that silently returns the
    input unchanged wastes its share of the corruption probability."""
    outputs = {corrupt_english("Good morning.", random.Random(seed)) for seed in SEEDS}
    assert "good morning." in outputs  # lower_first
    assert "Good morning" in outputs  # drop_period
    assert "good morning" in outputs  # lower_first_drop_period
    assert "GOOD MORNING." in outputs  # upper_all


def test_question_and_exclamation_marks_are_kept():
    """The Spanish target has ¿...? and ¡...!, so dropping these would make the
    input ambiguous."""
    for s in ["Are you coming?", "Stop!"]:
        for seed in SEEDS:
            assert corrupt_english(s, random.Random(seed))[-1] == s[-1]


def test_empty_string_is_returned_unchanged():
    for seed in SEEDS:
        assert corrupt_english("", random.Random(seed)) == ""
