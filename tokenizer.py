import heapq
import json
import regex as re
from collections import Counter, defaultdict
from itertools import pairwise

from tqdm import tqdm


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """
    A basic implementation of the byte pair encoding tokenizer

    https://en.wikipedia.org/wiki/Byte-pair_encoding
    """

    SPECIAL_TOKENS = ["<pad>", "<eos>", "<2en>", "<2es>"]

    def __init__(self, special_tokens=None):
        self.utf8_offset = 256
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new_id
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(self.utf8_offset)}

        # Special tokens
        self.special_tokens: list[str] = list(special_tokens or self.SPECIAL_TOKENS)
        self.special_to_id: dict[str, int] = {}
        self.special_ids: set[int] = set()

        # Encode cache to lookup duplicate chunks
        self._cache: dict[str, list[int]] = {}

        # Use the GPT2 regex
        # https://github.com/openai/gpt-2/blob/master/src/encoder.py#L53
        self.pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )

    def train(self, text: str, num_merges=50, progress: bool = False):
        if self.merges:
            raise ValueError("Model is already trained")

        # Split the input text into chunks
        chunks = self.pat.findall(text)

        # Count duplicates so each unique chunk is only processed once
        chunk_freqs = Counter(chunks)

        # Encode each unique chunk into UTF-8 byte IDs
        words = [list(c.encode("utf-8")) for c in chunk_freqs]
        freqs = list(chunk_freqs.values())

        # Run the merge loop. The bar is closed after the loop, so an early break
        # still leaves the terminal on a fresh line
        bar = tqdm(range(self.utf8_offset, self.utf8_offset + num_merges),
                   desc="merges", unit="merge", disable=not progress)
        for new_id in bar:
            counts = Counter()

            for ids, f in zip(words, freqs):
                for pair in pairwise(ids):
                    # Add the frequency of the chunk each time to avoid needing
                    # to process duplicate chunks. Neat!
                    counts[pair] += f

            if not counts:
                break

            # Tiebreaker for equal counts
            pair = min(counts, key=lambda p: (-counts[p], p))

            # Quit if no further merges are possible
            if counts[pair] == 1:
                break

            # Show how often the winning pair occurs: training stops when this reaches 1
            bar.set_postfix(count=counts[pair], refresh=False)

            # Add the new pair to the list of merges
            self.merges[pair] = new_id

            # And add the new token to the vocab, by looking up the existing ids in the vocab
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            words = [merge(ids, pair, new_id) for ids in words]
        bar.close()

        # And don't forget to load the special IDs
        self._assign_special_ids()

    def train_better(self, text: str, num_merges=50, progress: bool = False):
        if self.merges:
            raise ValueError("Model is already trained")

        # Split the input text into chunks
        chunks = self.pat.findall(text)

        # Count duplicates so each unique chunk is only processed once
        chunk_freqs = Counter(chunks)

        # Encode each unique chunk into UTF-8 byte IDs
        words = [list(c.encode("utf-8")) for c in chunk_freqs]
        freqs = list(chunk_freqs.values())

        # Generate the list of counts once
        counts = Counter()
        where = defaultdict(set)
        for i, (ids, f) in enumerate(zip(words, freqs)):
            for pair in pairwise(ids):
                # Add the frequency of the chunk each time to avoid needing
                # to process duplicate chunks. Neat!
                counts[pair] += f
                where[pair].add(i)

        # A heap of (-count, pair), so heap[0] is always the pair with the highest
        # count, with ties going to the smallest pair (the same order as train()).
        # heapq can't update an entry in place, so when a count changes we push a
        # new entry and skip the outdated one when it reaches the top
        heap = [(-c, p) for p, c in counts.items()]
        heapq.heapify(heap)

        # Run the merge loop. The bar is closed after the loop, so an early break
        # still leaves the terminal on a fresh line
        bar = tqdm(range(self.utf8_offset, self.utf8_offset + num_merges),
                   desc="merges", unit="merge", disable=not progress)
        for new_id in bar:
            # Take the pair with the highest count. An entry is current only if its
            # count still matches counts; anything else is outdated and discarded.
            # Deleted pairs read as 0, which never matches, since 0 is never pushed
            pair = None
            while heap:
                neg_count, candidate = heapq.heappop(heap)
                if counts.get(candidate, 0) == -neg_count:
                    pair = candidate
                    break

            # If the heap ran out, no pairs are left at all
            if pair is None:
                break

            # Quit if no further merges are possible
            if counts[pair] <= 1:
                break

            # Show how often the winning pair occurs: training stops when this reaches 1
            bar.set_postfix(count=counts[pair], refresh=False)

            # Every pair whose count goes up or down in this merge. Each needs a new
            # heap entry afterwards, decreases included: otherwise its only entry
            # holds the old count, gets discarded as outdated, and the pair is lost
            changed = set()

            # Now for each chunk containing this pair, subtract each of its pairs from
            # counts, scaled by that chunks frequency
            for idx in where[pair]:
                for p in pairwise(words[idx]):
                    counts[p] -= freqs[idx]
                    changed.add(p)

                    # And now since it no longer can win a merge, remove it from counts
                    # to speed up the search. Also pop from the where dict bc why not?
                    if counts[p] == 0:
                        del counts[p]
                        where.pop(p, None)

                # Now merge the new pair in the word
                words[idx] = merge(words[idx], pair, new_id)
                    
                # Now recount the pairs and update the totals
                for p in pairwise(words[idx]):
                    counts[p] += freqs[idx]
                    where[p].add(idx)
                    changed.add(p)

            # Push each changed pair once, with its final count. Pairs that reached 0
            # were deleted from counts and can never win again, so they get no entry
            for p in changed:
                if p in counts:
                    heapq.heappush(heap, (-counts[p], p))

            # Add the new pair to the list of merges
            self.merges[pair] = new_id

            # And add the new token to the vocab, by looking up the existing ids in the vocab
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        bar.close()

        # And don't forget to load the special IDs
        self._assign_special_ids()

    @property
    def vocab_size(self) -> int:
        return self.utf8_offset + len(self.merges) + len(self.special_tokens)

    def encode(self, text: str) -> list[int]:
        """
        Tokenize a string into a series of integer tokens based on trained
        merges.
        """
        if not self.merges:
            raise ValueError("No merge dictionary loaded")

        ids = []
        for chunk in self.pat.findall(text):
            # If chunk is new, encode it and save it in the cache
            if chunk not in self._cache:
                self._cache[chunk] = self._encode_chunk(list(chunk.encode("utf-8")))

            # Join all the chunks into one big tokenized array of IDs
            ids.extend(self._cache[chunk])
        return ids

    def decode(self, ids: list[int], show_special: bool = False) -> str:
        # data =  b"".join(self.vocab[i] for i in ids if i not in self.special_ids)
        # return data.decode("utf-8", errors="replace")

        id_to_special = {v: k for k, v in self.special_to_id.items()}
        parts = []
        for i in ids:
            if i in id_to_special:
                if show_special:
                    parts.append(id_to_special[i].encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    def _encode_chunk(self, ids: list[int]) -> list[int]:
        while len(ids) >= 2:
            # Of the adjacent pairs in this chunk, find the one learned earliest
            pair = min(pairwise(ids), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break  # no adjacent pair was ever merged in training
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def _assign_special_ids(self) -> None:
        if not self.merges:
            raise ValueError("No merge dictionary loaded")

        base = self.utf8_offset + len(self.merges)
        self.special_to_id = {
            tok: base + i for i, tok in enumerate(self.special_tokens)
        }
        self.special_ids = set(self.special_to_id.values())

        self.pad_id = self.special_to_id["<pad>"]
        self.eos_id = self.special_to_id["<eos>"]
        self.en_id = self.special_to_id["<2en>"]
        self.es_id = self.special_to_id["<2es>"]

    def save(self, path) -> None:
        """
        Save the trained tokenizer to a JSON file.

        Only the regex and the ordered merges are stored. The vocab is rebuilt
        from the merges on load, and the encode cache is not saved.
        """
        if not self.merges:
            raise ValueError("Cannot save an untrained tokenizer")

        state = {
            "version": 2,
            "pattern": self.pat.pattern,
            # Dicts keep insertion order, so this list is in training order.
            # The merge at index i created token utf8_offset + i.
            "merges": [[a, b] for (a, b) in self.merges],
            "special_tokens": self.special_tokens
        }
        with open(path, "w", encoding="utf-8") as f:
            # Compact output: no indentation or spaces after separators
            json.dump(state, f, separators=(",", ":"))

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        """
        Construct a tokenizer from a file written by save().
        """
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)

        if state.get("version") not in (1, 2):
            raise ValueError(
                f"Unsupported tokenizer file version: {state.get('version')}"
            )

        tok = cls(special_tokens=state.get("special_tokens"))
        tok.pat = re.compile(state["pattern"])

        # Replay the merges in order, rebuilding merges and vocab exactly as train() did
        for i, (a, b) in enumerate(state["merges"]):
            new_id = tok.utf8_offset + i
            if a not in tok.vocab or b not in tok.vocab:
                raise ValueError(f"Merge {i} refers to an unknown token: ({a}, {b})")
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]

        # And don't forget to load the special IDs
        tok._assign_special_ids()

        return tok
