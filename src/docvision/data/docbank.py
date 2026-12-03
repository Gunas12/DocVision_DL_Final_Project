"""DocBank loader: token-level layout labels from the annotation archive (text + boxes, no images).

Raw data is the annotation archive ``data/raw/docbank/DocBank_500K_txt.zip`` (see
``scripts/download_data.py --docbank-txt``). Every page is one ``.txt`` file; every line is
10 tab-separated columns::

    word  x0  y0  x1  y1  r  g  b  fontname  label

Conventions:
* Boxes are ``[x0, y0, x1, y1]`` on the 0-1000 scale used by DocBank (checked by
  ``scripts/prepare_docbank_subset.py``, which reports the largest coordinate it sees).
* Labels are token-level layout classes (``title``, ``paragraph``, ...), NOT BIO tags.
* The subset is selected at document level: pages of one arXiv paper never cross splits.
* DocBank has no line items, amounts or arithmetic. It is the second dataset for the
  layout-aware tagger only; relation head and validation work on CORD receipts.
"""

from __future__ import annotations

import json
import random
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ZIP = Path("data/raw/docbank/DocBank_500K_txt.zip")
DEFAULT_MANIFEST = Path("data/splits/docbank_subset_v1.json")
ZIP_PREFIX = "DocBank_500K_txt/"
SPLITS = ("train", "validation", "test")
DEFAULT_SIZES = {"train": 10_000, "validation": 1_000, "test": 1_000}

# Layout classes listed on the DocBank dataset card. The card text says 12 classes but its
# table has 13 columns; the real count is reported by prepare_docbank_subset.py.
DOCBANK_LABELS = (
    "abstract",
    "author",
    "caption",
    "date",
    "equation",
    "figure",
    "footer",
    "list",
    "paragraph",
    "reference",
    "section",
    "table",
    "title",
)

_PAGE_RE = re.compile(r"^(?P<doc>.+)_(?P<page>\d+)$")


@dataclass
class DocBankSample:
    sample_id: str
    split: str
    basename: str  # page file name without ".txt" (image would be "<basename>_ori.jpg")
    words: list[str]
    boxes: list[list[int]]
    labels: list[str]


def doc_key(basename: str) -> str:
    """Document id of a page: the file name without the trailing ``_<page number>``."""
    m = _PAGE_RE.match(basename)
    return m.group("doc") if m else basename


def parse_page(lines: Iterable[str]) -> tuple[list[str], list[list[int]], list[str]]:
    """Parse the lines of one page file. Malformed lines and empty words are skipped."""
    words: list[str] = []
    boxes: list[list[int]] = []
    labels: list[str] = []
    for line in lines:
        cols = line.rstrip("\r\n").split("\t")
        if len(cols) != 10:
            continue
        word = cols[0].strip()
        if not word:
            continue
        try:
            box = [int(v) for v in cols[1:5]]
        except ValueError:
            continue
        words.append(word)
        boxes.append(box)
        labels.append(cols[9].strip())
    return words, boxes, labels


def clamp_box(box: list[int]) -> list[int]:
    """Clip to 0-1000 and order the coordinates (the tagger rejects reversed boxes)."""
    x0, y0, x1, y1 = (max(0, min(1000, v)) for v in box)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def select_subset(
    basenames: Iterable[str], seed: int = 13, sizes: dict[str, int] | None = None
) -> dict[str, list[str]]:
    """Pick pages for each split by shuffling whole documents with a fixed seed.

    A document goes to the first split (train, validation, test) that still has room for all
    its pages, so a document is never split. Sizes can end slightly below the target.
    """
    sizes = sizes or DEFAULT_SIZES
    docs: dict[str, list[str]] = defaultdict(list)
    for name in sorted(set(basenames)):
        docs[doc_key(name)].append(name)
    keys = sorted(docs)
    random.Random(seed).shuffle(keys)

    chosen: dict[str, list[str]] = {s: [] for s in SPLITS}
    for key in keys:
        pages = docs[key]
        for split in SPLITS:
            if len(chosen[split]) + len(pages) <= sizes[split]:
                chosen[split].extend(pages)
                break
        if all(len(chosen[s]) >= sizes[s] for s in SPLITS):
            break
    return {s: sorted(v) for s, v in chosen.items()}


def make_manifest(
    basenames: Iterable[str], seed: int = 13, sizes: dict[str, int] | None = None
) -> dict[str, Any]:
    sizes = sizes or DEFAULT_SIZES
    splits = select_subset(basenames, seed, sizes)
    return {
        "name": "docbank_subset_v1",
        "source": "liminghao1630/DocBank DocBank_500K_txt.zip (Apache-2.0)",
        "seed": seed,
        "split_unit": "document (all pages of one arXiv paper stay in one split)",
        "requested_sizes": sizes,
        "sizes": {s: len(v) for s, v in splits.items()},
        "documents": {s: len({doc_key(b) for b in v}) for s, v in splits.items()},
        "image_file_pattern": "DocBank_500K_ori_img/<basename>_ori.jpg",
        "splits": splits,
    }


def load_docbank_split(
    split: str,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    zip_path: str | Path = DEFAULT_ZIP,
) -> Iterator[DocBankSample]:
    """Yield the pages of one split of the frozen subset, read from the annotation zip."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    with zipfile.ZipFile(zip_path) as zf:
        for i, basename in enumerate(manifest["splits"][split]):
            with zf.open(f"{ZIP_PREFIX}{basename}.txt") as f:
                lines = f.read().decode("utf-8").splitlines()
            words, boxes, labels = parse_page(lines)
            yield DocBankSample(
                sample_id=f"docbank-{split}-{i:05d}",
                split=split,
                basename=basename,
                words=words,
                boxes=[clamp_box(b) for b in boxes],
                labels=labels,
            )