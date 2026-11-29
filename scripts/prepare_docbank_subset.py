"""Select the frozen DocBank subset and write data/splits/docbank_subset_v1.json.

Pages are chosen with a fixed seed at document level (all pages of one paper stay in one
split). Targets: 10,000 train / 1,000 validation / 1,000 test pages.

Statistics (label counts, largest box coordinate) are computed on train and validation only.
Test page files are NOT opened here: the test set is touched once, on test day.

Usage: python scripts/prepare_docbank_subset.py [--seed 13]
"""

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docvision.data.docbank import (
    DEFAULT_MANIFEST,
    DEFAULT_ZIP,
    DOCBANK_LABELS,
    ZIP_PREFIX,
    make_manifest,
    parse_page,
)


def split_stats(zf: zipfile.ZipFile, basenames: list[str]) -> dict:
    labels: Counter = Counter()
    n_words, max_coord, bad_lines = 0, 0, 0
    for name in basenames:
        lines = zf.read(f"{ZIP_PREFIX}{name}.txt").decode("utf-8").splitlines()
        words, boxes, labs = parse_page(lines)
        bad_lines += len([ln for ln in lines if ln.strip()]) - len(words)
        n_words += len(words)
        labels.update(labs)
        if boxes:
            max_coord = max(max_coord, max(max(b) for b in boxes))
    return {
        "pages": len(basenames),
        "words": n_words,
        "mean_words_per_page": round(n_words / max(1, len(basenames)), 1),
        "max_box_coordinate": max_coord,
        "skipped_lines": bad_lines,
        "label_counts": dict(labels.most_common()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    zip_path, out = ROOT / DEFAULT_ZIP, ROOT / DEFAULT_MANIFEST
    if out.exists():
        raise SystemExit(f"{out} already exists. The subset is frozen; do not regenerate it.")

    with zipfile.ZipFile(zip_path) as zf:
        names = [
            n[len(ZIP_PREFIX) : -len(".txt")]
            for n in zf.namelist()
            if n.startswith(ZIP_PREFIX) and n.endswith(".txt")
        ]
        print("pages in archive:", len(names))
        manifest = make_manifest(names, seed=args.seed)
        manifest["stats"] = {
            "train": split_stats(zf, manifest["splits"]["train"]),
            "validation": split_stats(zf, manifest["splits"]["validation"]),
            "test": "not read (test protocol)",
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    print("sizes:", manifest["sizes"], "documents:", manifest["documents"])
    for split in ("train", "validation"):
        s = manifest["stats"][split]
        print(split, {k: v for k, v in s.items() if k != "label_counts"})
        print(split, "labels:", s["label_counts"])
        unknown = set(s["label_counts"]) - set(DOCBANK_LABELS)
        if unknown:
            print("WARNING unknown labels:", sorted(unknown))


if __name__ == "__main__":
    main()