import random

import pytest
from translator import dataset
from translator.dataset import build_batch, build_example, corrupt_english, filter_pairs, load_examples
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
    clean_example = build_example(tok, *pairs[0])
    n_es = len(tok.encode("Buenos dias.")) + 1  # + <eos>
    for example in batch:
        assert example.x != clean_example.x
        assert example.y[-n_es:] == clean_example.y[-n_es:]


def test_build_batch_falls_back_to_clean_when_corruption_is_too_long(tok, monkeypatch):
    monkeypatch.setattr(dataset, "corrupt_english", lambda en, rng: en + " and many more words")
    en, es = PAIRS[0]
    clean_example = build_example(tok, en, es)
    batch = build_batch(tok, [(en, es)], random.Random(0), p_corrupt=1.0, block_size=len(clean_example.x))
    assert batch == [clean_example]


def test_filter_pairs_keeps_pairs_that_fit_exactly_and_drops_longer_ones(tok):
    limit = len(build_example(tok, *PAIRS[0])[0])
    pairs = [PAIRS[0], ("Good morning. " * 5, "Buenos dias. " * 5), PAIRS[0]]
    assert filter_pairs(tok, pairs, block_size=limit) == [PAIRS[0], PAIRS[0]]


def write_split(path, pairs):
    """Write pairs in the en\\tes format that data/prepare_data.py produces."""
    path.write_text("".join(f"{en}\t{es}\n" for en, es in pairs), encoding="utf-8")
    return path


def test_load_examples_matches_build_example_in_file_order(tok, tmp_path):
    path = write_split(tmp_path / "split.tsv", PAIRS)
    assert load_examples(tok, path, block_size=1000) == [build_example(tok, en, es) for en, es in PAIRS]


def test_load_examples_drops_on_full_length_not_prompt_length(tok, tmp_path):
    """The limit applies to the whole of x (prompt + Spanish), since that's what the
    model takes. A pair with a short prompt but a long Spanish side must be dropped."""
    limit = len(build_example(tok, *PAIRS[0]).x)
    long_target = ("Go.", "Ve. " * 20)
    long_ex = build_example(tok, *long_target)
    # The case this test exists for: the prompt fits, but the whole example doesn't
    assert long_ex.prefix_len <= limit < len(long_ex.x)

    path = write_split(tmp_path / "split.tsv", [PAIRS[0], long_target, PAIRS[0]])
    examples = load_examples(tok, path, block_size=limit)
    # PAIRS[0] fits exactly (len(x) == limit), so it is kept both times
    assert examples == [build_example(tok, *PAIRS[0])] * 2
