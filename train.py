"""
Train the decoder-only translator on data/train.tsv.

Usage (from the parent folder, until the imports are fixed):
    python -m translator.train                      # full run
    python -m translator.train --max-steps 300 \\
        --eval-interval 100                         # quick check of the whole pipeline

Metrics are written to checkpoints/log.jsonl as the run goes; plot them with
    python -m translator.plot_training
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import sacrebleu

# Avoid memory fragmentation
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from translator.data.readers import read_pairs
from translator.dataset import build_batch, collate, load_examples, filter_pairs, build_example
from translator.models.factory import build_model
from translator.models.config import TransformerConfig, ModelArchitecture
from translator.tokenizer import BPETokenizer
from translator.translate import translate

DATA_DIR = Path(__file__).parent / "data" / "prepared"
CKPT_DIR = Path(__file__).parent / "checkpoints"

# Model hyperparameters. vocab_size isn't here: it always comes from the tokenizer
BLOCK_SIZE = 80  # Fits 99% of training inputs
D_MODEL = 640
NUM_HEADS = 10
NUM_LAYERS = 8
DROPOUT = 0.1
BIAS = True

# Training hyperparameters (starting points from TRANSLATION_ROADMAP.md section 6)
BATCH_SIZE = 256
PEAK_LR = 4e-4
MIN_LR = PEAK_LR * 0.1
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 2000
GRAD_CLIP = 1.0
N_CHRF = 2000  # val pairs translated for chrF at each eval
N_SAMPLES = 5  # fixed val pairs printed at each eval
P_CORRUPT = 0.2  # Probability of applying a grammatic error to the english string
LABEL_SMOOTHING = 0.1
TRAIN_EVAL_SIZE = 20000 # Number of pairs used for static train loss evaluation


class JsonlLogger:
    """
    Append one JSON object per line to a file, flushed after every write, so the
    log is complete even if the run crashes or is stopped, and can be plotted mid-run.
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")  # each run starts a fresh log

    def log(self, **fields) -> None:
        self.f.write(json.dumps(fields) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def get_lr(step: int, max_steps: int) -> float:
    """
    Linear warmup to PEAK_LR, then cosine decay to MIN_LR at max_steps.
    """
    if step < WARMUP_STEPS:
        return PEAK_LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, max_steps - WARMUP_STEPS)
    return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def batches(examples, batch_size: int, rng: random.Random):
    """
    Yield (X, Y) batches forever: shuffle at the start of each epoch, then walk the
    list in runs of batch_size. Also yields the epoch number.
    """
    epoch = 0
    examples = list(examples)  # don't shuffle the caller's list
    while True:
        rng.shuffle(examples)
        for i in range(0, len(examples), batch_size):
            yield epoch, examples[i : i + batch_size]
        epoch += 1


def autocast(device: str):
    """
    Run the forward pass in bf16 on the GPU: about 1.5x faster, and it lets
    scaled_dot_product_attention use the flash attention kernel. Weights, gradients
    and the optimizer stay in fp32. bf16 has fp32's exponent range, so unlike fp16
    it needs no GradScaler. On CPU this does nothing.
    """
    return torch.autocast(
        device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"
    )


@torch.no_grad()
def val_loss(model, examples, pad_id: int, device, label_smoothing: float) -> float:
    """
    Mean loss per trained token over the whole val set.

    Each batch's loss is a mean over its own trained tokens, so weight it by that
    count. Otherwise batches with few Spanish tokens would count as much as big ones.
    """
    model.eval()
    total, n_tokens = 0.0, 0
    for i in range(0, len(examples), BATCH_SIZE):
        X, Y, P = collate(examples[i : i + BATCH_SIZE], pad_id)
        X, Y, P = X.to(device), Y.to(device), P.to(device)
        with autocast(device):
            _, loss = model(X, Y, label_smoothing=label_smoothing)
        n = (Y != -100).sum().item()
        total += loss.item() * n
        n_tokens += n
    model.train()
    return total / n_tokens


def evaluate_translations(model, tok, pairs) -> tuple[float, int]:
    """
    Translate each pair's English and score against its Spanish with chrF.
    Returns the chrF score and how many translations didn't reach <eos>.
    """
    hyps, unfinished = [], 0
    for en, _ in pairs:
        hyp, finished = translate(model, tok, en)
        hyps.append(hyp)
        unfinished += not finished
    refs = [[es for _, es in pairs]]
    return sacrebleu.corpus_chrf(hyps, refs).score, unfinished


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--eval-interval", type=int, default=1_000)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--out", type=Path, default=CKPT_DIR / "best.pt")
    parser.add_argument(
        "--log",
        type=Path,
        default=CKPT_DIR / "log.jsonl",
        help="where to write the metrics log (default: checkpoints/log.jsonl)",
    )
    args = parser.parse_args()

    torch.manual_seed(1)
    rng = random.Random(1)
    aug_rng = random.Random(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # TF32 matmuls on Ampere+ GPUs: a free speedup with no practical effect on accuracy
    torch.set_float32_matmul_precision("high")

    # Load the tokenizer
    tok = BPETokenizer.load(DATA_DIR / "bpe.json")

    # Set configuration
    config = TransformerConfig(
        architecture=ModelArchitecture.DECODER,
        vocab_size=tok.vocab_size,
        block_size=BLOCK_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        bias=BIAS,
    )

    # Keep raw strings so we can introduce grammatical errors during training.
    print("Loading training pairs...", flush=True)
    t0 = time.perf_counter()
    train_pairs = read_pairs(DATA_DIR / "train.tsv")
    print(f"Loaded {len(train_pairs):,} training pairs in {time.perf_counter() - t0:.2f}s", flush=True)

    print("Filtering training pairs...", flush=True)
    t0 = time.perf_counter()
    train_pairs = filter_pairs(tok, train_pairs, block_size=config.block_size)
    print(f"Kept {len(train_pairs):,} training pairs after filtering in {time.perf_counter() - t0:.2f}s", flush=True)

    val_data = load_examples(tok, DATA_DIR / "val.tsv", block_size=config.block_size)

    # And generate a static dataset similar to val_data, from the training data, which
    # can be used to evaluate train loss with smoothing disabled at each eval step
    # Tokenize once, since this will never be changing
    train_eval = [
        build_example(tok, en, es)
        for en, es in random.Random(0).sample(train_pairs, TRAIN_EVAL_SIZE)
    ]

    # Raw val pairs for the translation checks. val.tsv keeps Tatoeba's short-to-long
    # order, so take a fixed random sample: the first N would only be the shortest
    # sentences. A fixed sample (own seed) keeps scores comparable between evals and runs
    val_pairs = read_pairs(DATA_DIR / "val.tsv")
    chrf_pairs = random.Random(0).sample(val_pairs, N_CHRF)
    sample_pairs = chrf_pairs[:N_SAMPLES]

    steps_per_epoch = math.ceil(len(train_pairs) / BATCH_SIZE)
    print(
        f"{len(train_pairs):,} train / {len(val_data):,} val examples | "
        f"{steps_per_epoch} steps per epoch | {args.max_steps / steps_per_epoch:.1f} epochs"
    )

    # Construct the model
    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{n_params / 1e6:.2f}M parameters | device={device} | peak lr={PEAK_LR} | "
        f"head_size={config.head_size}"
    )
    opti = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=WEIGHT_DECAY)

    # First log line records the settings, so every log says which run produced it
    logger = JsonlLogger(args.log)
    logger.log(
        event="config",
        model=config.to_dict(),
        n_params=n_params,
        batch_size=BATCH_SIZE,
        peak_lr=PEAK_LR,
        min_lr=MIN_LR,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        grad_clip=GRAD_CLIP,
        max_steps=args.max_steps,
        p_corrupt=P_CORRUPT,
    )

    # Startup check: an untrained model should score about ln(vocab_size)
    init_loss = val_loss(model, val_data, tok.pad_id, device, 0.0)
    train_eval_loss = val_loss(model, train_eval, tok.pad_id, device, 0.0)
    print(
        f"initial val loss {init_loss:.3f} (expect ≈ ln({tok.vocab_size}) = "
        f"{math.log(tok.vocab_size):.3f})"
    )
    logger.log(event="eval", step=0, val_loss=init_loss, train_eval_loss=train_eval_loss)

    best_chrf = -1.0
    running_loss, running_n = 0.0, 0
    t0 = time.perf_counter()
    batch_iter = batches(train_pairs, BATCH_SIZE, rng)

    for step in range(args.max_steps):
        epoch, pairs = next(batch_iter)
        batch = build_batch(tok, pairs, aug_rng, P_CORRUPT, config.block_size)
        X, Y, P = collate(batch, tok.pad_id)
        X, Y, P = X.to(device), Y.to(device), P.to(device)

        # A batch with no trained targets would give a NaN loss
        assert (Y != -100).any(), f"step {step}: batch has no trained targets"

        lr = get_lr(step, args.max_steps)
        for group in opti.param_groups:
            group["lr"] = lr

        with autocast(device):
            _, loss = model(X, Y, LABEL_SMOOTHING)
        opti.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opti.step()

        running_loss += loss.item()
        running_n += 1

        if (step + 1) % args.log_interval == 0:
            elapsed = time.perf_counter() - t0
            train_loss = running_loss / running_n
            print(
                f"step {step + 1:6} | epoch {epoch} | train loss {train_loss:.3f} | "
                f"lr {lr:.2e} | grad norm {grad_norm:.2f} | {elapsed:.0f}s"
            )
            logger.log(
                event="train",
                step=step + 1,
                epoch=epoch,
                train_loss=train_loss,
                lr=lr,
                grad_norm=grad_norm.item(),
                time=elapsed,
            )
            running_loss, running_n = 0.0, 0

        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            vl = val_loss(model, val_data, tok.pad_id, device, 0.0)
            tl = val_loss(model, train_eval, tok.pad_id, device, 0.0)
            chrf, unfinished = evaluate_translations(model, tok, chrf_pairs)
            print(
                f"\n=== eval @ step {step + 1} | val loss {vl:.3f} | train eval loss {tl:.3f} | val chrF {chrf:.1f} | "
                f"{unfinished}/{len(chrf_pairs)} without <eos> ==="
            )
            logger.log(
                event="eval",
                step=step + 1,
                val_loss=vl,
                train_eval_loss=tl,
                val_chrf=chrf,
                unfinished=unfinished,
                time=time.perf_counter() - t0,
            )
            for en, es in sample_pairs:
                hyp, finished = translate(model, tok, en)
                print(
                    f"  EN:  {en}\n  REF: {es}\n  OUT: {hyp}\n{'' if finished else '  [no <eos>]'}"
                )

            if chrf > best_chrf:
                best_chrf = chrf
                args.out.parent.mkdir(parents=True, exist_ok=True)
                model.save(
                    args.out,
                    tokenizer=str(DATA_DIR / "bpe.json"),
                    step=step + 1,
                    val_loss=vl,
                    val_chrf=chrf,
                )
                print(f"  saved new best (chrF {chrf:.1f}) to {args.out}")

            # Also keep the final model. Late in a run, chrF changes less between evals
            # than its noise, so the best-chrF checkpoint is often just a lucky eval
            if step + 1 == args.max_steps:
                final_out = args.out.with_stem(f"{args.out.stem}_final")
                args.out.parent.mkdir(parents=True, exist_ok=True)
                model.save(
                    final_out,
                    tokenizer=str(DATA_DIR / "bpe.json"),
                    step=step + 1,
                    val_loss=vl,
                    val_chrf=chrf,
                )
                print(f"  saved final model (chrF {chrf:.1f}) to {final_out}")
            print()

    logger.close()
    print(f"done in {time.perf_counter() - t0:.0f}s | best val chrF {best_chrf:.1f}")
    print(f"metrics log: {args.log}")


if __name__ == "__main__":
    main()
