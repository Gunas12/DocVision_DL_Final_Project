"""Create the data figures for the report in report/figures/.

Figures (PNG, sized for an IEEE two-column page):
  cord_entities.png     CORD entities per field (train and validation)
  cord_length.png       words per receipt (train and validation)
  docbank_classes.png   DocBank training class frequencies (log scale), read from the committed manifest
  ocr_noise_example.png one validation receipt: clean vs low / medium / high OCR noise

Test data is not used. Run after the data is downloaded:  python scripts/plot_data.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docvision.data.augment import LEVELS, add_ocr_noise, build_distractor_pool
from docvision.data.cord import load_cord_split
from docvision.data.schema import FIELDS

OUT = ROOT / "report" / "figures"
CORD_ROOT = ROOT / "data" / "raw" / "cord-v2"
DOCBANK_MANIFEST = ROOT / "data" / "splits" / "docbank_subset_v1.json"
SEED = 13

# Field colours follow the review UI design (docs/ui_spec.md).
FIELD_COLOURS = {
    "ITEM_NAME": "#1f77b4",
    "QTY": "#9467bd",
    "UNIT_PRICE": "#2ca02c",
    "PRICE": "#2ca02c",
    "SUBTOTAL": "#ff7f0e",
    "TAX": "#ff7f0e",
    "SERVICE": "#ff7f0e",
    "DISCOUNT": "#ff7f0e",
    "TOTAL": "#d62728",
}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "figure.dpi": 200})


def entity_counts(samples) -> Counter:
    """Number of entities per field: one entity starts at one B- label."""
    counts: Counter = Counter()
    for s in samples:
        counts.update(label[2:] for label in s.labels if label.startswith("B-"))
    return counts


def plot_cord_entities(train, val) -> None:
    ct, cv = entity_counts(train), entity_counts(val)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = range(len(FIELDS))
    ax.bar([i - 0.2 for i in x], [ct[f] for f in FIELDS], 0.4, label="train", color="#4c72b0")
    ax.bar([i + 0.2 for i in x], [cv[f] for f in FIELDS], 0.4, label="validation", color="#dd8452")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f.replace("_", "\n") for f in FIELDS], fontsize=5.5)
    ax.set_yscale("log")
    ax.set_ylabel("entities (log scale)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "cord_entities.png")
    plt.close(fig)


def plot_cord_length(train, val) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    bins = range(0, 141, 10)
    ax.hist([len(s.words) for s in train], bins=bins, alpha=0.7, label="train", color="#4c72b0")
    ax.hist([len(s.words) for s in val], bins=bins, alpha=0.7, label="validation", color="#dd8452")
    ax.set_xlabel("words per receipt")
    ax.set_ylabel("receipts")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "cord_length.png")
    plt.close(fig)


def plot_docbank_classes() -> None:
    manifest = json.loads(DOCBANK_MANIFEST.read_text(encoding="utf-8"))
    counts = manifest["stats"]["train"]["label_counts"]
    names = sorted(counts, key=counts.get)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.barh(names, [counts[n] for n in names], color="#4c72b0")
    ax.set_xscale("log")
    ax.set_xlabel("words in the training subset (log scale)")
    fig.tight_layout()
    fig.savefig(OUT / "docbank_classes.png")
    plt.close(fig)


def _draw(ax, sample, title: str) -> None:
    for word, box, label in zip(sample.words, sample.boxes, sample.labels):
        x0, y0, x1, y1 = box
        field = label[2:] if label != "O" else None
        colour = FIELD_COLOURS.get(field, "#999999")
        ax.add_patch(Rectangle((x0, y0), max(x1 - x0, 1), max(y1 - y0, 1), fill=False, ec=colour, lw=0.5))
        ax.text(x0, y0, word, fontsize=2.5, va="bottom", color=colour)
    ax.set_xlim(0, 1000)
    ax.set_ylim(1000, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)


def plot_noise_example(train, val) -> None:
    pool = build_distractor_pool(train)
    sample = next((s for s in val if 15 <= len(s.words) <= 35), val[0])
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 3.0))
    _draw(axes[0], sample, "clean")
    for ax, (name, cfg) in zip(axes[1:], LEVELS.items()):
        _draw(ax, add_ocr_noise(sample, cfg, SEED, pool), name)
    fig.tight_layout()
    fig.savefig(OUT / "ocr_noise_example.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = list(load_cord_split("train", CORD_ROOT))
    val = list(load_cord_split("validation", CORD_ROOT))
    plot_cord_entities(train, val)
    plot_cord_length(train, val)
    plot_docbank_classes()
    plot_noise_example(train, val)
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()