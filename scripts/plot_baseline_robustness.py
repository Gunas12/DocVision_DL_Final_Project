"""Plot validation micro entity F1 from the B0/B1 error analysis export."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary = json.loads((ROOT / "runs/baseline_robustness.json").read_text())["summary"]
    levels = ["clean", "low", "medium", "high"]
    xs = range(len(levels))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    ax.plot(xs, [summary[k]["b0_f1"] for k in levels], "s--", color="#a24621", label="B0 · rules")
    ax.errorbar(xs, [summary[k]["b1_mean_f1"] for k in levels],
                yerr=[summary[k]["b1_sample_sd"] for k in levels], color="#145e78",
                marker="o", capsize=5, label="B1 · three-seed mean ± 1 SD")
    ax.set(xticks=list(xs), xticklabels=[x.title() for x in levels], ylim=(0, 1),
           xlabel="Simulated OCR noise level", ylabel="Micro entity F1",
           title="Field extraction on 100 CORD validation receipts")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    fig.savefig(ROOT / "runs/baseline_robustness.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
