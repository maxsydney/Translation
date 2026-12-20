"""
Compare beam search with greedy decoding (k=1) by chrF, sweeping the beam width k and
the length normalization exponent alpha, on several samples of the validation pairs:
    - random: drawn from all pairs
    - one per length bucket: drawn only from pairs whose English is that many tokens long

If beam search helps more on longer sentences, its gain over greedy should grow from one
bucket to the next. The summary table at the end puts those gains side by side.

The tables are written to a markdown file (--out), and the terminal shows a progress bar.

Usage (from the parent folder):
    python -m translator.evaluation.beam_search
    python -m translator.evaluation.beam_search --sets random --n 200   # quick check
"""

import argparse
import random
import time
from pathlib import Path
from typing import TextIO

import sacrebleu
import torch
from tqdm import tqdm

from translator.data.readers import read_pairs
from translator.dataset import filter_pairs
from translator.model import GeneralPurposeTransformer
from translator.tokenizer import BPETokenizer
from translator.train import CKPT_DIR, DATA_DIR
from translator.translate import translate

Pairs = list[tuple[str, str]]

N_SAMPLE = 2000
BEAM_WIDTHS = [2, 8, 10]
ALPHAS = [0.0, 0.6, 1.0, 2.0]

# Every (k, alpha) to run, greedy first. alpha only ranks finished hypotheses against each
# other. Greedy stops at its first one, so alpha can't change its output and one run is enough
SETTINGS = [(1, 0.0)] + [(k, alpha) for k in BEAM_WIDTHS for alpha in ALPHAS]

# Shortest and longest English length in each bucket, in tokens, both inclusive
LENGTH_BUCKETS = {
    "1-5": (1, 5),
    "6-8": (6, 8),
    "9-12": (9, 12),
    "13+": (13, float("inf")),
}


def bucket_by_length(tok: BPETokenizer, pairs: Pairs) -> dict[str, Pairs]:
    """
    Group the pairs by the token length of their English side.
    Returns:
        - One list of pairs per name in LENGTH_BUCKETS
    """
    buckets = {key: [] for key in LENGTH_BUCKETS}

    for pair in pairs:
        prompt_len = len(tok.encode(pair[0]))
        for name, (short, long) in LENGTH_BUCKETS.items():
            if short <= prompt_len <= long:
                buckets[name].append(pair)

    return buckets

def sample_pairs(pairs: Pairs, n: int) -> Pairs:
    """
    A fixed random sample, so that every decoder setting and every run sees the same pairs
    """
    if len(pairs) < n:
        raise ValueError(f"Asked for {n} pairs, but only {len(pairs)} are available")
    return random.Random(0).sample(pairs, n)


def sweep(
    model: GeneralPurposeTransformer,
    tok: BPETokenizer,
    pairs: Pairs,
    out: TextIO,
    progress: tqdm,
) -> dict[tuple[int, float], float]:
    """
    Translate the pairs with greedy, then with every (k, alpha), and write one row of a
    markdown table to out for each. progress advances by one per translation:
        - chrF:      corpus score, and its difference from greedy
        - better / worse: number of sentences whose own chrF beats / trails greedy's
        - len ratio: total output characters / total reference characters
        - no eos:    translations cut off at the block size
    Returns:
        - The chrF difference from greedy for each (k, alpha)
    """
    refs = [es for _, es in pairs]
    ref_chars = sum(len(ref) for ref in refs)

    print("| k | alpha | chrF | vs greedy | better | worse | len ratio | no eos | time |", file=out)
    print("|---|---|---|---|---|---|---|---|---|", file=out)

    greedy_score, greedy_sentence_scores = None, None
    gains = {}
    for k, alpha in SETTINGS:
        progress.set_postfix(k=k, alpha=alpha)
        start = time.perf_counter()
        results = []
        for en, _ in pairs:
            results.append(translate(model, tok, en, n_beams=k, alpha=alpha))
            progress.update()
        elapsed = time.perf_counter() - start

        hyps = [hyp for hyp, _ in results]
        unfinished = sum(not finished for _, finished in results)
        score = sacrebleu.corpus_chrf(hyps, [refs]).score
        sentence_scores = [
            sacrebleu.sentence_chrf(hyp, [ref]).score for hyp, ref in zip(hyps, refs)
        ]

        # The first setting is greedy: every later row is compared with it
        if greedy_score is None:
            greedy_score, greedy_sentence_scores = score, sentence_scores

        if k > 1:
            gains[k, alpha] = score - greedy_score

        better = sum(s > g for s, g in zip(sentence_scores, greedy_sentence_scores))
        worse = sum(s < g for s, g in zip(sentence_scores, greedy_sentence_scores))
        len_ratio = sum(len(hyp) for hyp in hyps) / ref_chars

        print(
            f"| {k} | {'-' if k == 1 else alpha} | {score:.2f} | {score - greedy_score:+.2f} | "
            f"{better} | {worse} | {len_ratio:.3f} | {unfinished} | {elapsed:.0f}s |",
            file=out,
            flush=True,  # keep the finished rows if the run is stopped early
        )

    return gains


def write_summary(gains: dict[str, dict[tuple[int, float], float]], out: TextIO) -> None:
    """
    Write the chrF difference from greedy, with one row per (k, alpha) and one column per
    sample, so a trend with length reads from left to right
    """
    print("\nchrF vs greedy, by sample\n", file=out)
    print("| k | alpha | " + " | ".join(gains) + " |", file=out)
    print("|---|---" + "|---" * len(gains) + "|", file=out)
    for k in BEAM_WIDTHS:
        for alpha in ALPHAS:
            cells = " | ".join(f"{gain[k, alpha]:+.2f}" for gain in gains.values())
            print(f"| {k} | {alpha} | {cells} |", file=out)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=CKPT_DIR / "opensub_640.pt")
    parser.add_argument("--n", type=int, default=N_SAMPLE, help="pairs in each sample")
    set_names = ["random", *LENGTH_BUCKETS]
    parser.add_argument("--sets", nargs="+", choices=set_names, default=set_names)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "results.md",
        help="where to write the tables (default: evaluation/results.md)",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(DATA_DIR / "bpe.json")
    model, _ = GeneralPurposeTransformer.load(args.checkpoint, map_location=device)
    model.eval()

    # A pair that doesn't fit in the block would be cut off whatever the decoder does
    pairs = filter_pairs(tok, read_pairs(DATA_DIR / "val.tsv"), model.config.block_size)

    # Draw every sample before the first sweep, so a problem here shows up right away
    samples = {}
    if "random" in args.sets:
        samples["random"] = sample_pairs(pairs, args.n)
    if any(name in args.sets for name in LENGTH_BUCKETS):
        buckets = bucket_by_length(tok, pairs)
        for name in LENGTH_BUCKETS:
            if name in args.sets:
                samples[name] = sample_pairs(buckets[name], args.n)

    gains = {}
    n_translations = len(SETTINGS) * sum(len(sample) for sample in samples.values())
    # Opened only now, so a problem above can't wipe the results of an earlier run
    with (
        open(args.out, "w", encoding="utf-8") as out,
        tqdm(total=n_translations, unit="sent") as progress,
    ):
        for name, sample in samples.items():
            progress.set_description(name)
            mean_words = sum(len(en.split()) for en, _ in sample) / len(sample)
            print(
                f"\n{name}: {len(sample)} pairs, {mean_words:.1f} English words on average\n",
                file=out,
            )
            gains[name] = sweep(model, tok, sample, out, progress)

        write_summary(gains, out)

    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
