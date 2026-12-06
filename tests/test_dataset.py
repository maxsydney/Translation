import random

import pytest
from translator import dataset
from translator.dataset import build_batch, build_example, corrupt_english, filter_pairs
from translator.tokenizer import BPETokenizer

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


@pytest.fixture(scope="module")
def tok():
    """Tiny tokenizer. Merges are few, so it stays close to byte-level and fast."""
    t = BPETokenizer()
    t.train("Good morning. Buenos dias. Are you coming?", 5)
    return t


PAIRS = [("Good morning.", "Buenos dias."), ("Are you coming?", "Vienes?"), ("Go.", "Ve.")]


def test_build_batch_without_corruption_matches_build_example(tok):
    batch = build_batch(tok, PAIRS, random.Random(0), p_corrupt=0.0, block_size=1000)
    assert batch == [build_example(tok, en, es) for en, es in PAIRS]


def test_build_batch_corrupts_input_but_not_target(tok):
    """With p=1 every English prompt changes, while the Spanish tokens the model is
    trained to produce must stay exactly the same."""
    pairs = [("Good morning.", "Buenos dias.")] * 20
    batch = build_batch(tok, pairs, random.Random(0), p_corrupt=1.0, block_size=1000)
    clean_x, clean_y = build_example(tok, *pairs[0])
    n_es = len(tok.encode("Buenos dias.")) + 1  # + <eos>
    for x, y in batch:
        assert x != clean_x
        assert y[-n_es:] == clean_y[-n_es:]


def test_build_batch_falls_back_to_clean_when_corruption_is_too_long(tok, monkeypatch):
    monkeypatch.setattr(dataset, "corrupt_english", lambda en, rng: en + " and many more words")
    en, es = PAIRS[0]
    clean_x, clean_y = build_example(tok, en, es)
    batch = build_batch(tok, [(en, es)], random.Random(0), p_corrupt=1.0, block_size=len(clean_x))
    assert batch == [(clean_x, clean_y)]


def test_filter_pairs_keeps_pairs_that_fit_exactly_and_drops_longer_ones(tok):
    limit = len(build_example(tok, *PAIRS[0])[0])
    pairs = [PAIRS[0], ("Good morning. " * 5, "Buenos dias. " * 5), PAIRS[0]]
    assert filter_pairs(tok, pairs, block_size=limit) == [PAIRS[0], PAIRS[0]]
