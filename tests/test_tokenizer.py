import json
import sys
from pathlib import Path

import pytest
from translator.data.readers import read_sentences
from translator.tokenizer import BPETokenizer


@pytest.fixture(scope="module")
def wiki_tok():
    """
    Tokenizer trained on the example from
    https://en.wikipedia.org/wiki/Byte-pair_encoding#Example
    """
    tok = BPETokenizer()
    tok.train("aaabdaaabac", 3)
    return tok


@pytest.fixture(scope="module")
def chunk_tok():
    """
    "ab, ab, ab" splits into ['ab', ',', ' ab', ',', ' ab'].
    Merges must stay inside a chunk, so ', ab' can never be learned.
    """
    tok = BPETokenizer()
    tok.train("ab, ab, ab", 10)
    return tok


class TestTraining:
    def test_wikipedia_example(self, wiki_tok):
        # Three merges in a row
        assert wiki_tok.merges == {(97, 97): 256, (97, 98): 257, (256, 257): 258}
        assert wiki_tok.vocab[257] == b"ab"
        assert wiki_tok.vocab[258] == b"aaab"

    def test_chunking(self, chunk_tok):
        # ab (3 times) -> 256, then ' ' + ab (2 times) -> 257, then no pairs are left
        assert chunk_tok.merges == {(97, 98): 256, (32, 256): 257}
        assert chunk_tok.vocab[256] == b"ab"
        assert chunk_tok.vocab[257] == b" ab"

        # Training stopped early, even though 10 merges were allowed
        assert len(chunk_tok.vocab) == 258

    def test_no_retraining(self, wiki_tok):
        with pytest.raises(ValueError):
            wiki_tok.train("this should not train")


class TestEncoding:
    def test_wikipedia_example(self, wiki_tok):
        # aaab d aaab a c
        assert wiki_tok.encode("aaabdaaabac") == [258, 100, 258, 97, 99]

    def test_chunking(self, chunk_tok):
        # 'ab' | ',' | ' ab' | ',' | ' ab'
        assert chunk_tok.encode("ab, ab, ab") == [256, 44, 257, 44, 257]


class TestDecoding:
    def test_wikipedia_example(self, wiki_tok):
        assert wiki_tok.decode([258, 100, 258, 97, 99]) == "aaabdaaabac"

    def test_roundtrip(self, chunk_tok):
        test_string = "this isn't a real string, it's a    test string"

        assert chunk_tok.decode(chunk_tok.encode(test_string)) == test_string

    def test_roundtrip_with_merges(self, chunk_tok):
        # ' abab' -> [32, 97, 98, 97, 98] -> [32, 256, 256] -> [257, 256]
        s = "ab ab, abab"
        ids = chunk_tok.encode(s)
        assert ids == [256, 257, 44, 257, 256]
        assert chunk_tok.decode(ids) == s

    @pytest.mark.parametrize(
        "s",
        [
            "¿Dónde está?",  # 2-byte UTF-8 characters: ¿ ó á
            "emoji 🙂",  # 4-byte UTF-8 character
            "line one\nline two",  # newlines, as in the sentence-pair file
            "",  # empty input
        ],
    )
    def test_roundtrip_unseen(self, chunk_tok, s):
        assert chunk_tok.decode(chunk_tok.encode(s)) == s


DATA_DIR = Path(__file__).parent.parent / "data"


@pytest.mark.skipif(
    not (DATA_DIR / "train.tsv").exists(),
    reason="run data/prepare_data.py first to create the splits",
)
def test_real_data():
    """
    Train on a sample of the train split and measure compression on the val split,
    the same way the real tokenizer is trained and evaluated.
    """
    train_sentences = read_sentences(DATA_DIR / "train.tsv")
    val_sentences = read_sentences(DATA_DIR / "val.tsv")

    assert len(train_sentences) > 2000

    # Every 50th sentence: the files are in the raw file's order (short sentences
    # first), so taking a stride covers every sentence length.
    training_data = "\n".join(train_sentences[::50])
    test_data = "\n".join(val_sentences)

    tok = BPETokenizer()
    tok.train(training_data, 500)

    n_ids = len(tok.encode(test_data))
    n_bytes = len(test_data.encode("utf-8"))
    assert n_ids < n_bytes

    ratio = n_ids / n_bytes
    assert ratio < 0.6


class TestSpecialTokens:
    def test_special_token_ids(self, wiki_tok):
        """
        Check that the special tokens get the last 4 ids, after the merges
        """
        # Tokenizer has 3 merges, so the special tokens should get ids
        # 259-262
        assert wiki_tok.special_to_id == {"<pad>": 259, "<eos>": 260, "<2en>": 261, "<2es>": 262}

    def test_vocab_size(self, wiki_tok):
        """
        Check that the vocab_size property counts correct (incl special tokens)
        """
        assert wiki_tok.vocab_size == 263

    def test_encode_special_tokens(self, wiki_tok):
        """
        Check that encode never produces special tokens
        """
        assert not (set(wiki_tok.encode("<pad> <eos> <2en> <2es>")) & wiki_tok.special_ids)

    def test_save_load_keeps_special_tokens(self, wiki_tok, tmp_path):
        """
        Saving and loading must give the same special token names and ids
        """
        path = tmp_path / "bpe.json"
        wiki_tok.save(path)
        loaded = BPETokenizer.load(path)

        assert loaded.special_tokens == wiki_tok.special_tokens
        assert loaded.special_to_id == wiki_tok.special_to_id
        assert loaded.vocab_size == wiki_tok.vocab_size
        assert loaded.eos_id == wiki_tok.eos_id

    def test_version_1_file_loads(self, tmp_path):
        """
        A version 1 file has no "special_tokens" field. Loading it must fall back
        to the default special tokens, so data/bpe.json keeps working.
        """
        path = tmp_path / "bpe_v1.json"
        state = {
            "version": 1,
            "pattern": BPETokenizer().pat.pattern,
            "merges": [[97, 97], [97, 98], [256, 257]],
        }
        path.write_text(json.dumps(state), encoding="utf-8")

        loaded = BPETokenizer.load(path)
        assert loaded.special_tokens == BPETokenizer.SPECIAL_TOKENS
        assert loaded.special_to_id == {"<pad>": 259, "<eos>": 260, "<2en>": 261, "<2es>": 262}

    def test_ids_follow_learned_merges_after_early_stop(self, chunk_tok):
        """
        chunk_tok asked for 10 merges but stopped after 2, so the special ids must
        start at 256 + 2 = 258, not 256 + 10 = 266.
        """
        assert len(chunk_tok.merges) == 2
        assert chunk_tok.pad_id == 258
        assert chunk_tok.special_to_id == {"<pad>": 258, "<eos>": 259, "<2en>": 260, "<2es>": 261}


class TestSaveLoad:
    def test_roundtrip(self, chunk_tok, tmp_path):
        path = tmp_path / "bpe.json"
        chunk_tok.save(path)
        loaded = BPETokenizer.load(path)

        # Same learned state
        assert loaded.merges == chunk_tok.merges
        assert loaded.vocab == chunk_tok.vocab
        assert loaded.pat.pattern == chunk_tok.pat.pattern

        # And it behaves the same
        s = "ab ab, abab"
        assert loaded.encode(s) == chunk_tok.encode(s) == [256, 257, 44, 257, 256]
        assert loaded.decode(loaded.encode(s)) == s

    def test_merge_order_preserved(self, wiki_tok, tmp_path):
        # 258 is built from 256 and 257, so the merges must be replayed in order
        path = tmp_path / "bpe.json"
        wiki_tok.save(path)
        loaded = BPETokenizer.load(path)

        assert list(loaded.merges.items()) == [
            ((97, 97), 256),
            ((97, 98), 257),
            ((256, 257), 258),
        ]
        assert loaded.vocab[258] == b"aaab"

    def test_save_untrained_raises(self, tmp_path):
        with pytest.raises(ValueError):
            BPETokenizer().save(tmp_path / "bpe.json")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
