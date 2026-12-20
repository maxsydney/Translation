"""
Plot the metrics log written by train.py.

Usage (from the parent folder, until the imports are fixed):
    python -m translator.plot_training                          # checkpoints/log.jsonl
    python -m translator.plot_training run_a.jsonl run_b.jsonl  # compare runs
    python -m translator.plot_training --show                   # open a window too

Works on a log that's still being written, so you can check a run part way through.
"""

import argparse
import json
from pathlib import Path

import matplotlib
from matplotlib import style
style.use('ggplot')

CKPT_DIR = Path(__file__).parent / "checkpoints"


def read_log(path: Path) -> dict[str, list[dict]]:
    """
    Read a JSONL log and group its rows by event type ("config", "train", "eval").
    A half-written last line (run still going) is skipped.
    """
    rows: dict[str, list[dict]] = {"config": [], "train": [], "eval": []}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.setdefault(row.get("event", ""), []).append(row)
    return rows


def column(rows: list[dict], key: str) -> tuple[list, list]:
    """
    The (step, value) series for one metric, skipping rows that don't have it
    (e.g. the step-0 eval has a val loss but no chrF).
    """
    pts = [(r["step"], r[key]) for r in rows if key in r]
    return [s for s, _ in pts], [v for _, v in pts]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("logs", type=Path, nargs="*", default=[CKPT_DIR / "log.jsonl"],
                        help="one or more log files (default: checkpoints/log.jsonl)")
    parser.add_argument("--out", type=Path, default=None,
                        help="image to write (default: next to the first log, as .png)")
    parser.add_argument("--show", action="store_true", help="also open a window")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")  # write the file only; works without a display
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_chrf, ax_lr) = plt.subplots(
        3, 1, figsize=(9, 10), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1]}
    )
    multi = len(args.logs) > 1

    for i, path in enumerate(args.logs):
        rows = read_log(path)
        color = f"C{i}"
        name = f"{path.stem}: " if multi else ""

        # Loss: train as a thin line (noisy, logged often), val as markers (fewer points)
        steps, vals = column(rows["train"], "train_loss")
        ax_loss.plot(steps, vals, color=color, alpha=0.5, linewidth=1, label=f"{name}train (smoothed)")
        steps, vals = column(rows["eval"], "val_loss")
        ax_loss.plot(steps, vals, color=color, marker="o", markersize=3, linewidth=2,
                     label=f"{name}val")
        steps, vals = column(rows["eval"], "train_eval_loss")
        if vals:  # older logs don't have this field
            ax_loss.plot(steps, vals, color=color, linestyle="--", marker="x", markersize=4,
                         label=f"{name}train eval")

        steps, vals = column(rows["eval"], "val_chrf")
        ax_chrf.plot(steps, vals, color=color, marker="o", markersize=3, label=f"{name}val chrF")
        if vals:
            best = max(range(len(vals)), key=vals.__getitem__)
            ax_chrf.annotate(f"best {vals[best]:.1f} @ {steps[best]}", (steps[best], vals[best]),
                             textcoords="offset points", xytext=(-6, -14), ha="right",
                             fontsize=8, color=color)

        steps, vals = column(rows["train"], "lr")
        ax_lr.plot(steps, vals, color=color, label=name.rstrip(": ") or None)

    ax_loss.set_ylabel("loss (per trained token)")
    ax_loss.set_title("Training run" if not multi else "Training runs")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_chrf.set_ylabel("val chrF")
    ax_chrf.grid(alpha=0.3)
    if multi:
        ax_chrf.legend()

    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("step")
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_lr.grid(alpha=0.3)

    fig.tight_layout()
    out = args.out or args.logs[0].with_suffix(".png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
