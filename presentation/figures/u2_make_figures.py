"""Draw user#2's slide figures (S5, S6) from exported tagger run logs.

Usage: python presentation/figures/u2_make_figures.py <runs_dir>
<runs_dir> holds one folder per run id with metrics.jsonl and profile.json
(for example layoutlmv3_seed13/). Writes u2_model_inputs.pdf and u2_training.pdf
next to this script.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
SEEDS = (13, 42, 2024)
INK, INK_2, RULE = "#191919", "#666666", "#d9d9d9"
# Fixed entity colours (reference categorical slots 1-3), used on both slides.
MODELS = [  # run prefix, label, colour, params (M), inputs (text, layout, image)
    ("layoutlmv3", "M1 LayoutLMv3", "#257de0", 125.9, (True, True, True)),
    ("lilt", "M2 LiLT", "#f47230", 130.2, (True, True, False)),
    ("text_baseline", "B2 XLM-R", "#00b894", 277.5, (True, False, False)),
]

plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": RULE, "pdf.fonttype": 42,
})


def read_run(runs, run_id):
    lines = (runs / run_id / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    evals = [json.loads(line) for line in lines if '"kind": "eval"' in line]
    profile = json.loads((runs / run_id / "profile.json").read_text(encoding="utf-8"))
    return [e["val_f1"] for e in sorted(evals, key=lambda e: e["global_step"])], profile


def model_inputs():
    """S5: which signals each tagger reads."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    columns = ["Text", "Layout", "Image"]
    gap = 1.9
    for col, name in enumerate(columns):
        ax.text(col * gap + 0.7, 3.25, name, ha="center", va="center", color=INK_2)
    for row, (_, label, colour, params, uses) in enumerate(MODELS):
        y = 2.3 - row
        ax.text(-0.15, y, label, ha="right", va="center", fontweight="bold")
        for col, used in enumerate(uses):
            box = FancyBboxPatch((col * gap + 0.05, y - 0.32), 1.3, 0.64, boxstyle="round,pad=0,rounding_size=0.08",
                                 facecolor=colour if used else "white", edgecolor=colour if used else RULE,
                                 linewidth=1.2)
            ax.add_patch(box)
            ax.text(col * gap + 0.7, y, "used" if used else "not used", ha="center", va="center",
                    color="white" if used else INK_2, fontsize=10)
        ax.text(3 * gap + 0.2, y, f"{params:.1f} M params", ha="left", va="center", color=INK_2)
    ax.set_xlim(-2.4, 3 * gap + 2.0)
    ax.set_ylim(-0.2, 3.5)
    ax.axis("off")
    fig.savefig(OUT / "u2_model_inputs.pdf", bbox_inches="tight")
    plt.close(fig)


def training(runs):
    """S6: validation F1 per epoch (mean and range of 3 seeds) and median seconds per optimizer step."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.2), gridspec_kw={"width_ratios": [1.7, 1]})
    speeds, ends = [], []
    for prefix, label, colour, _, _ in MODELS:
        curves, steps = [], []
        for seed in SEEDS:
            f1, profile = read_run(runs, f"{prefix}_seed{seed}")
            curves.append(f1)
            steps.append(profile["mean_seconds_per_optimizer_step"])
        epochs = min(len(c) for c in curves)  # epochs reached by every seed
        x = range(1, epochs + 1)
        mean = [sum(c[i] for c in curves) / len(curves) for i in range(epochs)]
        left.fill_between(x, [min(c[i] for c in curves) for i in range(epochs)],
                          [max(c[i] for c in curves) for i in range(epochs)], color=colour, alpha=0.18, linewidth=0)
        left.plot(x, mean, color=colour, linewidth=2, label=label)
        ends.append([epochs, mean[-1], label])
        speeds.append((label, colour, sorted(steps)[len(steps) // 2]))
    ends.sort(key=lambda e: e[1])  # spread direct labels so they never overlap
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.018)
    for epochs, y, label in ends:
        left.text(epochs + 0.4, y, label, va="center", fontsize=10)
    left.legend(loc="lower right", frameon=False, fontsize=10)
    left.set_xlabel("Epoch (100 optimizer steps)")
    left.set_ylabel("Validation entity F1")
    left.set_ylim(0.70, 1.0)
    left.set_xlim(1, 21)
    left.set_xticks([1, 5, 10, 15, 20])
    left.grid(axis="y", color=RULE, linewidth=0.6)
    left.set_title("Validation F1 (line: mean of 3 seeds, band: range)", fontsize=11, color=INK, loc="left")
    for i, (label, colour, seconds) in enumerate(speeds):
        right.barh(i, seconds, height=0.55, color=colour)
        right.text(seconds + 0.01, i, f"{seconds:.2f} s", va="center", fontsize=10)
    right.set_yticks(range(len(speeds)), [s[0] for s in speeds])
    right.invert_yaxis()
    right.set_xlim(0, 0.8)
    right.set_xlabel("Seconds per optimizer step (median of 3 seeds)")
    right.set_title("Training speed", fontsize=11, color=INK, loc="left")
    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    right.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "u2_training.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    model_inputs()
    training(Path(sys.argv[1]))
