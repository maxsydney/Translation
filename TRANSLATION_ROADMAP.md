# Roadmap: English → Spanish translation with the decoder-only transformer

The core idea: **translation is just next-token prediction on a specially formatted sequence.**
We use the decoder-only `GeneralPurposeTransformer` in `model.py` (the same architecture
that generated Shakespeare). We teach it a format where an English sentence is followed by
its Spanish translation:

```
<2en> The cat is black. <2es> El gato es negro. <eos>
└── prompt (no loss) ────────┘└── target (loss) ─────┘
```

At inference time we feed `<2en> {english} <2es>` and let the model generate until it emits
`<eos>`. That's the whole idea. The architecture doesn't change. The work is in the
**tokenizer (written from scratch), the data format and the loss masking**.

**Constraint for this project:** the tokenizer uses only the Python standard library
(`re`, `collections`, `json`, `unicodedata`), with no `sentencepiece`, `tiktoken` or HF `tokenizers`.
You can remove `sentencepiece` from `pyproject.toml`. (`sacrebleu` is still suggested for
*evaluation* in Section 7. That's scoring, not tokenization, but you could write chrF yourself
as well; see the note there.)

> There's also an **encoder-decoder** design (the original *Attention Is All You Need* setup),
> described step by step in `../transformer-translation-guide.md`. This document is the decoder-only
> alternative: much less new model code, and it reuses `model.py` almost unchanged.

---

## Suggested file layout

```
translator/
├── data/
│   ├── spa.txt                  # raw Tatoeba pairs
│   ├── train.tsv / val.tsv / test.tsv
│   └── bpe.json                 # trained tokenizer: merges + special tokens
├── model.py                     # GeneralPurposeTransformer (+ the 2 small changes in Section 1)
├── tokenizerIF.py               # Tokenizer ABC
├── tokenizer.py                 # BPETokenizer(Tokenizer): written from scratch
├── tests/test_tokenizer.py      # round-trip, determinism, special-token tests
├── prepare_data.py              # download, clean, split, train the tokenizer
├── dataset.py                   # build sequences, masking, padding, batching
├── train.py                     # training loop + validation (loss and chrF/BLEU)
└── translate.py                 # load checkpoint, translate from the CLI
```

---

## 1. Model changes (small)

Only two changes to `model.py`. Both are backwards-compatible with the Shakespeare use.

### 1a. Ignore masked targets in the loss

```python
loss = F.cross_entropy(
    logits.view(B * T, -1), targets.view(B * T), ignore_index=-100
)
```

`-100` is already PyTorch's default `ignore_index`, so this is about making the intent explicit.
The real change is putting `-100` into the targets (Section 5). Any target equal to `-100`
is dropped from both the sum and the count of the mean, and gets zero gradient.

### 1b. Stop at end-of-sequence, and allow greedy decoding

**Scope: one sentence at a time (batch size B = 1).** We start with the simplest version:
`idx` always has exactly one row. Batched generation needs left-padding and an attention
mask (see Extensions, Section 10), and is added later.

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
             eos_id=None, greedy=False):
    if eos_id is not None:
        assert idx.size(0) == 1, "stopping at eos_id currently supports one sequence (B=1)"

    for _ in range(max_new_tokens):
        logits, _ = self(idx[:, -self.config.block_size:])
        logits = logits[:, -1, :]                                     # (1, vocab)
        if greedy:
            idx_next = logits.argmax(dim=-1, keepdim=True)            # (1, 1)
        else:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)

        if eos_id is not None and idx_next.item() == eos_id:
            break                                                     # translation finished
    return idx
```

- **Greedy decoding** (always take the most likely token) is the usual default for translation,
  because you want *the* translation, not a random sample.
- **`eos_id`** makes generation stop as soon as the model emits `<eos>`. With one row,
  that's a single check: `idx_next.item()` turns the `(1, 1)` tensor into a plain Python int.
- Without `eos_id`, `generate` still works with several rows as before (e.g. 5 Shakespeare
  samples that all start from the same token), so the Shakespeare use is unaffected.
- The assert makes the B = 1 assumption explicit, so passing a batch by mistake fails with a clear
  message, not with a confusing `.item()` error.

Optional: weight tying (`self.lm_head.weight = self.token_embedding_table.weight`). With an 8K
vocabulary this saves about 3M parameters, and it usually helps on small datasets.

---

## 2. Data

### Source

Tatoeba English–Spanish pairs from manythings.org: `https://www.manythings.org/anki/spa-eng.zip`.
`spa.txt` is tab-separated: `english \t spanish \t attribution`. It has about 140K pairs, mostly
short everyday sentences.

### Preparation (`prepare_data.py`)

1. Parse into `(en, es)` pairs, dropping the attribution column.
2. **NFC-normalize** every sentence: `unicodedata.normalize("NFC", s).strip()`.
   This matters more with a byte-level tokenizer: `á` can be stored as one code point
   (`U+00E1`, 2 bytes) *or* as `a` + combining accent (`U+0061 U+0301`, 3 bytes). Without
   normalization, these give different byte sequences and therefore different tokens for the
   same letter.
3. **Don't lowercase.** Spanish capitalization and accents (`¿`, `ñ`, `á`) are part of what the
   model should learn.
4. **Split by English sentence, not by pair.** Tatoeba often has the same English sentence with
   several Spanish translations. If the copies end up in both train and test, the test score is inflated.
   Group pairs by `en`, shuffle the groups with a fixed seed, then split 90 / 5 / 5.
5. After the tokenizer is trained, filter by length (drop full sequences longer than
   `block_size`). Plot a length histogram first, to choose the cutoff.

**Check:** print 10 random pairs per split; check that no English sentence appears in two splits.

---

## 3. The BPE tokenizer, from scratch (`tokenizer.py`)

### 3.1 What we're building

**Byte-level BPE** (as in GPT-2):
- The base vocabulary is the **256 possible byte values**. Any UTF-8 text, including `ñ`, `¿` and
  emoji, can be represented, so there's **no `<unk>` token**.
- **Training** repeatedly finds the most frequent adjacent pair of tokens and merges it into a
  new token, until the vocabulary reaches the target size.
- **Encoding** converts text to bytes and applies the learned merges in the order they were learned.
- **Decoding** maps each token to its bytes, concatenates them, and decodes as UTF-8.

The vocabulary layout:

```
IDs 0..255                       single bytes
IDs 256..256+M-1                 M learned merges, in the order they were learned
IDs 256+M .. 256+M+3             special tokens: <pad>, <eos>, <2en>, <2es>
vocab_size = 256 + M + 4         e.g. M = 7740 → vocab_size = 8000
```

Putting the special tokens **after** the merges keeps byte and merge IDs stable,
and adding more special tokens later (e.g. `<2fr>`) only ever *appends* to the vocabulary.

### 3.2 Pre-tokenization: split text before BPE

BPE runs **inside chunks**: the text is first split into word-like pieces, and merges never
cross a chunk boundary. Without this you'd learn tokens like `"o e"` or `"s, th"` that join
the end of one word to the start of the next, which wastes vocabulary on accidental neighbors.

A GPT-2-style pattern using only the standard `re` module (GPT-2 uses the third-party `regex`
module for `\p{L}`; `[^\W\d_]` is the stdlib way to say "any Unicode letter"):

```python
import re

PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+"""
)

PATTERN.findall("¿Dónde está la estación? I'm 25 años, niño.")
# ['¿', 'Dónde', ' está', ' la', ' estación', '?', ' I', "'m", ' 25', ' años', ',', ' niño', '.']
```

Points to note:
- **The leading space stays attached to the word** (`' está'`). So `"está"` at the start of a sentence
  and `" está"` mid-sentence are different tokens. That's normal, and it's how
  the model knows where words begin.
- **Accented letters stay inside words**, because `[^\W\d_]` is Unicode-aware.
- `¿` and `¡` are their own chunks (punctuation), which is good for Spanish.
- Numbers are split into groups of at most 3 digits, so the vocabulary doesn't fill up with specific numbers.

### 3.3 Training

The key speedup is **the word-count trick**. Since merges never cross chunk boundaries,
the corpus is equivalent to a table of *unique chunks with their counts*
(`{b" gato": 812, b" está": 2301, ...}`). Tatoeba's millions of bytes reduce to tens of
thousands of unique chunks. All counting is weighted by these counts.

Start with the simple version, which is easy to get right and to check:

```python
from collections import Counter

def merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of `pair`, scanning left to right."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

def train_bpe_simple(texts, num_merges):
    word_counts = Counter(
        chunk.encode("utf-8") for t in texts for chunk in PATTERN.findall(t)
    )
    words = {w: list(w) for w in word_counts}           # current token IDs per unique chunk
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}

    for k in range(num_merges):
        pair_counts = Counter()
        for w, ids in words.items():
            for p in zip(ids, ids[1:]):
                pair_counts[p] += word_counts[w]
        if not pair_counts:
            break                                       # nothing left to merge
        best = max(pair_counts, key=lambda p: (pair_counts[p], p))   # deterministic tie-break
        new_id = 256 + k
        merges[best] = new_id
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        words = {w: merge(ids, best, new_id) for w, ids in words.items()}
    return merges, vocab
```

This recounts every pair on every merge. It's fine for testing with a few hundred merges, but for
the full 7,740 merges on Tatoeba it can take a long time (tens of minutes or more).

**Faster version: incremental updates.** After merging `best`, only the chunks that *contained*
`best` change. Keep a running `pair_counts`, plus an index `where[pair] → set of chunks`, and
update only the affected chunks:

```python
from collections import Counter, defaultdict

def train_bpe(texts, num_merges):
    word_counts = Counter(
        chunk.encode("utf-8") for t in texts for chunk in PATTERN.findall(t)
    )
    words = {w: list(w) for w in word_counts}
    pair_counts, where = Counter(), defaultdict(set)
    for w, ids in words.items():
        for p in zip(ids, ids[1:]):
            pair_counts[p] += word_counts[w]
            where[p].add(w)

    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for k in range(num_merges):
        if not pair_counts:
            break
        best = max(pair_counts, key=lambda p: (pair_counts[p], p))
        new_id = 256 + k
        merges[best] = new_id
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]

        for w in where.pop(best):
            ids, c = words[w], word_counts[w]
            for p in zip(ids, ids[1:]):                 # remove this chunk's old pairs
                pair_counts[p] -= c
                if pair_counts[p] == 0:
                    del pair_counts[p]
            ids = merge(ids, best, new_id)
            words[w] = ids
            for p in zip(ids, ids[1:]):                 # add its new pairs
                pair_counts[p] += c
                where[p].add(w)
    return merges, vocab
```

The `where` sets can become stale (a chunk may be listed under a pair it no longer contains).
That's harmless: for such a chunk, the subtract and re-add cancel out exactly. The remaining
cost is the `max` over all pairs on each step. If it's still too slow, replace it with a heap
(`heapq`, with lazy deletion of outdated entries).

**Check:** the result must be **identical** to `train_bpe_simple` on a small corpus with the same
`num_merges`. That's your correctness test for the optimization.

### 3.4 Encoding and decoding

```python
def encode_chunk(self, chunk: str) -> list[int]:
    ids = list(chunk.encode("utf-8"))
    while len(ids) >= 2:
        # the pair that was learned EARLIEST (lowest new ID) is applied first
        pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
        if pair not in self.merges:
            break                                       # no learned merges left in this chunk
        ids = merge(ids, pair, self.merges[pair])
    return ids

def encode(self, text: str) -> list[int]:
    return [i for chunk in PATTERN.findall(text) for i in self.encode_chunk(chunk)]

def decode(self, ids) -> str:
    data = b"".join(self.vocab[i] for i in ids if i not in self.special_ids)
    return data.decode("utf-8", errors="replace")
```

- **Merges must be applied in learned order.** A later merge may depend on an earlier one (`" es"`
  might be built from `" e"` + `"s"`). Choosing the pair with the lowest merge ID gives the same
  result as replaying training on this chunk.
- **`errors="replace"`:** a sequence of IDs (e.g. a partially generated output) can end in the
  middle of a multi-byte UTF-8 character. Replacing the invalid bytes with `�` avoids a crash.
- **Speed:** cache `encode_chunk` results in a dictionary keyed by chunk. Tatoeba repeats the same
  words constantly, so tokenizing the whole dataset becomes fast.

### 3.5 Special tokens

| Token | ID | Role |
|---|---|---|
| `<pad>` | `256 + M + 0` | fills short sequences in a batch; never trained on |
| `<eos>` | `256 + M + 1` | **end of translation**: the model learns to emit this, and generation stops on it |
| `<2en>` | `256 + M + 2` | "an English source sentence follows" |
| `<2es>` | `256 + M + 3` | "**now write Spanish**": the trigger for the translation |

The important property: **`encode(text)` can never produce a special token ID.** Encoding only
works on bytes and learned merges, so if a user types the literal string `"<2es>"`, it becomes
ordinary tokens for `<`, `2`, `es`, `>`. Only your code inserts special tokens, as **raw IDs**.
User input can't trigger or confuse the format.

### 3.6 Saving and loading

Save the tokenizer as JSON (stdlib `json`). Since every merged token is two existing tokens, the
**ordered merge list is enough to rebuild the vocabulary**:

```python
def save(self, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "pattern": PATTERN.pattern,
            "merges": [[a, b] for (a, b), _ in sorted(self.merges.items(), key=lambda kv: kv[1])],
            "special_tokens": self.special_tokens,       # e.g. ["<pad>", "<eos>", "<2en>", "<2es>"]
        }, f)

@classmethod
def load(cls, path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for k, (a, b) in enumerate(d["merges"]):
        merges[(a, b)] = 256 + k
        vocab[256 + k] = vocab[a] + vocab[b]
    return cls(merges, vocab, d["special_tokens"])
```

Save the **pattern** too: encoding with a different regex from the one used in training
silently gives different tokens.

### 3.7 Fitting it into your `Tokenizer` interface

```python
class BPETokenizer(Tokenizer):
    SPECIALS = ["<pad>", "<eos>", "<2en>", "<2es>"]

    def __init__(self, merges, vocab, special_tokens=SPECIALS):
        self.merges, self.vocab = merges, vocab
        base = 256 + len(merges)
        self.special_tokens = list(special_tokens)
        self.special_to_id = {s: base + i for i, s in enumerate(self.special_tokens)}
        self.special_ids = set(self.special_to_id.values())
        self.pad_id = self.special_to_id["<pad>"]
        self.eos_id = self.special_to_id["<eos>"]
        self.en_id = self.special_to_id["<2en>"]
        self.es_id = self.special_to_id["<2es>"]
        self._cache = {}

    @classmethod
    def from_text(cls, text, vocab_size=8000):
        num_merges = vocab_size - 256 - len(cls.SPECIALS)
        merges, vocab = train_bpe(text.splitlines(), num_merges)
        return cls(merges, vocab)

    @property
    def vocab_size(self):
        return 256 + len(self.merges) + len(self.special_tokens)

    # encode_chunk / encode / decode / save / load from above

    def id_to_piece(self, i):          # for debugging masks
        if i in self.special_ids:
            return self.special_tokens[i - 256 - len(self.merges)]
        return self.vocab[i].decode("utf-8", errors="replace")
```

> Note: in `tokenizerIF.py`, `from_file` is missing its `@classmethod` decorator, so
> `BPETokenizer.from_file(path)` would pass `path` as `cls`. Add `@classmethod` above it.

**Train it on the training split only** (English and Spanish sentences together), so the
val/test text doesn't influence the vocabulary. Training on both languages together gives one
**shared** vocabulary, so names, numbers and cognates (*animal*, *hotel*, *-ción/-tion*) share tokens.

### 3.8 Tests (`tests/test_tokenizer.py`)

These catch nearly every BPE bug, and pytest is already in your dev dependencies:

- **Round trip on everything:** `decode(encode(s)) == s` for *every* sentence in train, val and
  test. With byte-level BPE this must hold exactly (that's the main correctness guarantee).
- **Known small example:** `train_bpe(["aaabdaaabac"], 3)` should first merge `aa`
  (the most frequent pair). Check by hand that the following merges are what you expect.
- **Simple vs fast trainer:** identical `merges` on a few thousand sentences.
- **Determinism:** training twice gives identical merges (this is why `max` has a tie-break).
- **Special tokens can't be injected:** `encode("<2es>")` contains none of the special IDs.
- **Statistics:** on the val set, bytes per token should be around **3–4** for an 8K vocabulary.
  About 1 means merges aren't being applied; much higher suggests the pre-tokenizer isn't splitting.
- **Inspect it:** print the 50 longest tokens and some random ones. You should see real
  pieces of words like `" estación"`, `" the"`, `"ción"`, `"ing"`. Odd tokens spanning
  punctuation and letters point to a problem with the regex.

### 3.9 Adding tokens to a model that's **already trained**

If you train from scratch with the tokenizer above, the special tokens are part of
`vocab_size` from the start, so there's nothing extra to do. But to add a token later
(e.g. `<2fr>`) to an existing checkpoint:

1. **Tokenizer:** append it to `special_tokens`. Thanks to the ID layout, it gets the next
   ID after the existing specials, and no existing ID changes. Don't add or relearn merges,
   because that would shift the special token IDs.
2. **Model:** grow the embedding and `lm_head`:

```python
def resize_vocab(model, new_vocab_size):
    old_emb, old_head = model.token_embedding_table, model.lm_head
    old_V, C = old_emb.weight.shape

    new_emb = nn.Embedding(new_vocab_size, C).to(old_emb.weight.device)
    new_head = nn.Linear(C, new_vocab_size).to(old_head.weight.device)
    with torch.no_grad():
        new_emb.weight[:old_V] = old_emb.weight            # keep learned rows
        new_head.weight[:old_V] = old_head.weight
        new_head.bias[:old_V] = old_head.bias
        new_emb.weight[old_V:] = old_emb.weight.mean(0)    # new rows start at the mean embedding
        new_head.weight[old_V:] = old_head.weight.mean(0)
        new_head.bias[old_V:] = old_head.bias.mean()

    model.token_embedding_table, model.lm_head = new_emb, new_head
    model.config.vocab_size = new_vocab_size
```

Initializing new rows at the **mean** (not at random) means the new token starts as a
"typical" token instead of noise, so fine-tuning has less to fix.

---

## 4. Sequence format

Every training example is:

```
[<2en>] + encode(english) + [<2es>] + encode(spanish) + [<eos>]
```

At inference, the prompt is just the first part, `[<2en>] + encode(english) + [<2es>]`. The
model has learned that after `<2es>` comes Spanish, then `<eos>`. **That's the "trigger":**
it isn't anything in the architecture, just a pattern the model learned from seeing it in every
training example.

---

## 5. Loss masking and batching (`dataset.py`)

### Build one training example

```python
def build_example(tok, en, es):
    src = [tok.en_id] + tok.encode(en) + [tok.es_id]
    tgt = tok.encode(es) + [tok.eos_id]
    ids = src + tgt

    x = ids[:-1]
    y = ids[1:]
    # targets are shifted by one, so only len(src) - 1 of them are prompt tokens
    n_prompt_targets = len(src) - 1
    y = [-100] * n_prompt_targets + y[n_prompt_targets:]
    return x, y
```

**Watch out for the off-by-one:** with a 10-token prompt, mask **9** targets, not 10.
Position 9 is where the input is `<2es>` and the target is the **first Spanish token**, which is
the most important prediction to train. Masking 10 would mean the model is never trained to
*start* a translation.

A worked example (`␣` = the leading space attached by the pre-tokenizer; pieces are illustrative):

| position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `x` | `<2en>` | `The` | `␣cat` | `␣is` | `␣black.` | `<2es>` | `El` | `␣gato` … |
| `y` | -100 | -100 | -100 | -100 | -100 | `El` | `␣gato` | `␣es` … |

The first trained prediction is *"given everything up to `<2es>`, predict `El`"*, and the last is
*"predict `<eos>`"*. So the model learns both **what** to translate and **when to stop**.
The prompt is still fully part of `x`: every Spanish position attends to it. It's only
excluded from the **loss**.

> Design choice: you can also train the model to predict the English (drop the `-100`s on the
> prompt). That adds a language-modelling signal on English and sometimes helps small datasets.
> Start with masking, and try it later as an experiment.

### Batching with padding

```python
def collate(batch, pad_id):
    T = max(len(x) for x, _ in batch)
    X = torch.full((len(batch), T), pad_id, dtype=torch.long)
    Y = torch.full((len(batch), T), -100, dtype=torch.long)   # padding gets no loss
    for i, (x, y) in enumerate(batch):
        X[i, : len(x)] = torch.tensor(x)
        Y[i, : len(y)] = torch.tensor(y)
    return X, Y
```

**No attention mask is needed for padding** because we pad on the **right**. Pad tokens always
come *after* the real tokens, and the causal mask already stops every real position from
attending to later ones. Padding only affects the loss, and `-100` handles that.

Optional speedup: **length bucketing**. Group examples of similar length into the same batch, so
there's less padding.

Pre-tokenize the whole dataset once (with the `encode_chunk` cache it's fast) and save the ID lists.
140K pairs fit easily in memory.

---

## 6. Training (`train.py`)

### Config

```python
config = GPTConfig(
    vocab_size=tok.vocab_size,   # 8000, including the 4 special tokens
    block_size=128,              # source + target + 3 special tokens; check your length histogram
    d_model=384,
    num_heads=6,
    num_layers=6,
    dropout=0.1,                 # less than Shakespeare: much more (and more varied) data
)
```

About 10–15M parameters. That's a good fit for about 140K pairs on a 12 GB GPU.

### Training hyperparameters (starting points)

| Setting | Value | Notes |
|---|---|---|
| batch size | 128 sequences | short sequences, so batches can be large |
| optimizer | AdamW, `weight_decay=0.1` | |
| peak LR | `5e-4` | linear warmup for about 500 steps, then cosine decay to about 10% |
| steps | 20K–40K | watch val loss; stop when val chrF stops improving |
| grad clipping | `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` | cheap stability |

### The loop

Same structure as the Shakespeare `train.py`, with three differences:
1. Batches come from the pair dataset and `collate` (Section 5), not random windows.
2. Evaluation reports **val loss and translation quality** (Section 7).
3. Save the checkpoint with the best **val chrF**, not just the best loss.

Save the tokenizer path with the checkpoint, so they're always loaded together:

```python
model.save("ckpt.pt", tokenizer="data/bpe.json", step=step, val_chrf=best_chrf)
```

### Sanity checks

- **Initial loss ≈ ln(vocab_size) + a bit:** ln(8000) ≈ 9.0. If it's much higher, check your targets.
- **Overfit one batch:** train on a single batch for about 200 steps; the loss should approach 0.
- **Print the masks:** for one example, print `tok.id_to_piece(x[i])` next to
  `tok.id_to_piece(y[i])` (or `-100`). The first unmasked row must have input `<2es>`.
- **Count trained tokens:** `(Y != -100).sum()` per batch should be about the total Spanish length + 1 per
  example. A value of 0 gives a `NaN` loss.

---

## 7. Evaluation

- **Val loss:** computed only on Spanish tokens and `<eos>`, thanks to the masking.
- **chrF and BLEU** on about 500 held-out pairs at every eval interval, translating **one
  sentence at a time** (B = 1, a simple loop over `translate`). On your GPU, 500 short sentences take
  well under a minute, which is fine at an eval interval of a few thousand steps. Batching it is
  an extension (Section 10). Using `sacrebleu`:

  ```python
  import sacrebleu
  hyps = [translate(model, tok, en) for en, _ in val_pairs[:500]]
  refs = [[es for _, es in val_pairs[:500]]]
  print(sacrebleu.corpus_chrf(hyps, refs).score, sacrebleu.corpus_bleu(hyps, refs).score)
  ```

  > Doing it from scratch too: **chrF** is easy to write yourself. It's the character n-gram
  > (n = 1..6) precision and recall between hypothesis and reference, combined as an F-score with β = 2.
  > It takes about 30 lines with `collections.Counter`. Check it against `sacrebleu` once, then use
  > yours if you like.

- **Print 5 fixed example translations** every eval. Seeing them improve is the most useful
  signal early on.
- Run the **test** split only once at the end. Use val for every decision.

---

## 8. Inference: triggering a translation (`translate.py`)

```python
import torch
from model import GeneralPurposeTransformer
from tokenizer import BPETokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
model, ckpt = GeneralPurposeTransformer.load("ckpt.pt", map_location=device)
model.eval()
tok = BPETokenizer.load(ckpt["tokenizer"])

def translate(model, tok, en, max_new_tokens=100):
    en = unicodedata.normalize("NFC", en.strip())               # same normalization as training
    prompt = [tok.en_id] + tok.encode(en) + [tok.es_id]         # special tokens as raw IDs
    idx = torch.tensor([prompt], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens, greedy=True, eos_id=tok.eos_id)[0].tolist()
    gen = out[len(prompt):]                                     # drop the prompt
    if tok.eos_id in gen:
        gen = gen[: gen.index(tok.eos_id)]                      # drop <eos> and anything after
    return tok.decode(gen)

if __name__ == "__main__":
    while True:
        en = input("EN> ").strip()
        if not en:
            break
        print("ES>", translate(model, tok, en))
```

Points to note:
- **Apply the same NFC normalization** as in training. Otherwise accented characters can encode
  differently.
- **Insert special tokens as IDs.** `encode("<2es>")` can't produce them, by design.
- **Slice off the prompt** so you only decode what the model generated.
- Keep `len(prompt) + max_new_tokens ≤ block_size`. `generate` crops the context, so a long
  input would otherwise have its start cut off partway through the translation.

---

## 9. Realistic expectations

- With about 140K Tatoeba pairs and about 12M parameters, expect good results on **short, everyday
  sentences** (*"I'm hungry."* → *"Tengo hambre."*, *"Where is the station?"* →
  *"¿Dónde está la estación?"*), and weaker results on long sentences, rare words, idioms and
  formal or technical language.
- Ballpark: on a Tatoeba-style test set, roughly chrF 50–65 / BLEU 25–40 at this scale. Treat these
  as a sanity range, not a target.
- Common failure modes and their causes:
  - **Repeats a word forever / never ends** → `<eos>` missing from targets, or `eos_id` not passed.
  - **Outputs English** → loss computed on the English prompt, or the masks are offset by one.
  - **Garbled accents (`Ã©`, `�`)** → missing NFC normalization, or decoding bytes as Latin-1 somewhere.
  - **Fine on train, poor on val** → overfitting, a leakage bug in the other direction, or val sentences much longer than train.

---

## 10. Extensions (once the baseline works)

1. **Bidirectional translation:** add ES→EN pairs with the markers swapped
   (`<2es> … <2en> … <eos>`). It's the same model and doubles the data.
   The trigger token chooses the output language.
2. **Batched generation (B > 1)** for faster evaluation:
   - **Left-pad** the prompts so every row ends with `<2es>` in the same column (new tokens are
     appended at the end, so right-padding would make the model continue after `<pad>`).
   - Pass an **attention mask** so real tokens don't attend to the left padding, and
     shift **position IDs** so each row's first real token is position 0.
   - Track a per-row `finished` flag (`finished |= idx_next.squeeze(1) == eos_id`), stop when
     `finished.all()`, and replace the tokens of finished rows with `<pad>`.
   - Check: batched outputs must exactly match one-at-a-time greedy outputs.
3. **Beam search** in place of greedy: keep the best *k* partial translations. It typically gives +1–2 BLEU.
4. **KV cache** in `generate`: faster inference (see `gptFromScratch/CHAT_ROADMAP.md`).
5. **Prefix-LM mask:** let the English part attend bidirectionally (all-ones in the top-left
   source×source block of the mask), and keep the Spanish part causal.
6. **Encoder-decoder:** the full original architecture with cross-attention
   (`../transformer-translation-guide.md`). Use your decoder-only results here as the baseline.
7. **Tokenizer experiments:** compare vocabulary sizes (4K / 8K / 16K) by val chrF. Smaller means
   longer sequences but fewer rare tokens; bigger means shorter sequences but sparser training per token.

### Decoder-only vs encoder-decoder, briefly

| | Decoder-only (this doc) | Encoder-decoder |
|---|---|---|
| New model code | 2 small changes | encoder, cross-attention, padding masks, two inputs |
| Source attention | causal (English tokens see only earlier English) | bidirectional (sees the whole sentence) |
| Efficiency for pure translation at small scale | slightly worse | slightly better: what it was designed for |
| Reuse | same model for chat, completion, anything | mainly input→output tasks |

---

## Checklist

- [ ] `model.py`: `ignore_index=-100` in `cross_entropy`; `eos_id` (B = 1) + `greedy` in `generate`
- [ ] `tokenizerIF.py`: add `@classmethod` to `from_file`
- [ ] `prepare_data.py`: download, **NFC-normalize**, split **by English sentence**
- [ ] `tokenizer.py`: pre-tokenization regex → `merge` → `train_bpe_simple`
- [ ] Tests: round trip, `"aaabdaaabac"` example, determinism, no special-token injection
- [ ] Fast `train_bpe` (incremental), verified identical to the simple version
- [ ] `encode` with chunk cache, `decode` with `errors="replace"`, JSON `save`/`load`
- [ ] Train the 8K tokenizer on the train split; check bytes/token ≈ 3–4; inspect tokens
- [ ] Length histogram → choose `block_size`, filter long pairs
- [ ] `dataset.py`: `build_example` (mask `len(src) - 1` targets); right-padded `collate`
- [ ] Sanity: print masked examples; initial loss ≈ 9; overfit one batch
- [ ] `train.py`: warmup + cosine, grad clipping, eval with val loss + chrF + 5 sample translations, save best
- [ ] `translate.py`: NFC, prompt with raw special IDs, greedy decode to `<eos>`, interactive CLI
- [ ] Final test-set chrF/BLEU, run once
- [ ] Extensions: bidirectional → batched generation (B > 1) → beam search → prefix-LM → encoder-decoder comparison
