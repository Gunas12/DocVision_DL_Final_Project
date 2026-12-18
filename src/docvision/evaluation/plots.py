"""Plot the validation export produced by scripts/compare_ocr_noise.py."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot_robustness(report, output):
    levels = ("clean", "low", "medium", "high")
    if report["split"] != "validation":
        raise ValueError("Expected validation results")
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    try:
        for model, label, color, marker in (
            ("M2", "LiLT", "#145e78", "o"),
            ("B2", "Text-only XLM-R", "#a24621", "s"),
        ):
            if model not in report["summary"]["clean"]:
                continue
            scores = [report["summary"][level][model] for level in levels]
            ax.errorbar(
                range(len(levels)),
                [s["mean_f1"] for s in scores],
                yerr=[s["sample_sd"] for s in scores],
                label=label,
                color=color,
                marker=marker,
                capsize=4,
            )
        ax.set(
            xticks=range(len(levels)),
            xticklabels=[s.title() for s in levels],
            ylim=(0, 1),
            xlabel="Simulated OCR noise",
            ylabel="Micro entity F1",
            title=f"Field extraction on {report['receipts']} CORD validation receipts",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(title="Three-seed mean ± 1 sample SD")
        fig.savefig(output, dpi=180)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_robustness(json.loads(args.results.read_text()), args.output)


if __name__ == "__main__":
    main()
