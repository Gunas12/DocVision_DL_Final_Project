"""Map-style dataset and collate helpers on top of the CORD loader.

``CordDataset`` is a plain map-style dataset (``__len__`` / ``__getitem__``), so it works with
``torch.utils.data.DataLoader`` without importing torch here.

Each item is a dict::

    {"id": str, "words": list[str], "boxes": list[[x0, y0, x1, y1]] (0-1000),
     "labels": list[int] (word-level label ids), "group_ids": list[int],
     "image": PIL.Image or None}

Label ids come from ``schema.LABEL2ID``. Subword alignment (label on the first subword,
``IGNORE_INDEX`` on the rest) is done by the Hugging Face processor in ``make_layoutlmv3_collate``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

from docvision.data.cord import DEFAULT_ROOT, CordSample, load_cord_split
from docvision.data.docbank import DocBankSample, load_docbank_split
from docvision.data.schema import LABEL2ID


class CordDataset:
    def __init__(
        self,
        samples: Sequence[CordSample],
        image_loader: Callable[[int], Any] | None = None,
    ) -> None:
        """``image_loader(index)`` returns a PIL image for ``sample.index``; None disables images."""
        self.samples = list(samples)
        self.image_loader = image_loader

    @classmethod
    def from_split(
        cls, split: str, root: str | Path = DEFAULT_ROOT, load_images: bool = True
    ) -> CordDataset:
        samples = list(load_cord_split(split, root))
        loader = None
        if load_images:
            # lazy import: only needed when images are requested
            from datasets import load_from_disk

            hf_split = load_from_disk(str(root))[split]

            def loader(index: int) -> Any:
                return hf_split[index]["image"].convert("RGB")

        return cls(samples, loader)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict[str, Any]:
        s = self.samples[i]
        return {
            "id": s.sample_id,
            "words": s.words,
            "boxes": s.boxes,
            "labels": [LABEL2ID[label] for label in s.labels],
            "group_ids": s.group_ids,
            "image": self.image_loader(s.index) if self.image_loader else None,
        }


def make_layoutlmv3_collate(processor: Any, max_length: int = 512) -> Callable[[list[dict]], Any]:
    """Collate function for LayoutLMv3 (``LayoutLMv3Processor`` built with ``apply_ocr=False``).

    The processor tokenises the words, aligns word labels to the first subword (others become
    -100), resizes the images and pads the batch. Returns a ``BatchEncoding`` of tensors with
    the keys ``input_ids``, ``attention_mask``, ``bbox``, ``pixel_values`` and ``labels``.
    """

    def collate(batch: list[dict]) -> Any:
        if any(item["image"] is None for item in batch):
            raise ValueError("LayoutLMv3 needs images: build the dataset with load_images=True")
        return processor(
            [item["image"] for item in batch],
            [item["words"] for item in batch],
            boxes=[item["boxes"] for item in batch],
            word_labels=[item["labels"] for item in batch],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )

    return collate


def window_ranges(
    token_counts: Sequence[int], max_tokens: int = 510, overlap_tokens: int = 0
) -> list[tuple[int, int]]:
    """Split a page into consecutive word windows of at most ``max_tokens`` subword tokens.

    ``token_counts[i]`` is the number of subword tokens of word ``i``. 510 leaves room for the two
    special tokens of a 512-token input. Returns ``(start, end)`` word ranges (end exclusive). With
    ``overlap_tokens > 0`` a window repeats up to that many tokens of the previous one. A single word
    longer than ``max_tokens`` gets its own window (the model truncates it). Evaluation uses no overlap,
    so every word is predicted exactly once.
    """
    if max_tokens < 1 or not 0 <= overlap_tokens < max_tokens:
        raise ValueError("need max_tokens >= 1 and 0 <= overlap_tokens < max_tokens")
    n = len(token_counts)
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end, total = start, 0
        while end < n and (end == start or total + token_counts[end] <= max_tokens):
            total += token_counts[end]
            end += 1
        ranges.append((start, end))
        if end >= n:
            break
        nxt, kept = end, 0
        while nxt > start + 1 and kept + token_counts[nxt - 1] <= overlap_tokens:
            nxt -= 1
            kept += token_counts[nxt]
        start = nxt
    return ranges


def count_word_tokens(words: Sequence[str], tokenizer: Any) -> list[int]:
    """Number of subword tokens per word, using a fast LayoutLMv3 tokenizer (no special tokens)."""
    if not words:
        return []
    encoding = tokenizer(
        list(words), boxes=[[0, 0, 0, 0]] * len(words), add_special_tokens=False
    )
    counts = [0] * len(words)
    for word_id in encoding.word_ids():
        if word_id is not None:
            counts[word_id] += 1
    return counts


class DocBankDataset:
    """DocBank pages cut into windows that fit the 512-token model input (no images).

    Each item is a dict ``{"id", "page_id", "split", "words", "boxes", "labels", "image", "word_range"}``
    with string labels (13 DocBank classes, see ``docbank.DOCBANK_LABELS``) and ``image`` None. This is the
    record format the trainer expects. ``word_range`` is the ``(start, end)`` word span of the page, so
    window predictions can be put back on the page. All windows are built in memory (about 1.5 GB for the
    10,000-page training subset); use ``limit`` for smoke tests.
    """

    def __init__(
        self,
        samples: Iterable[DocBankSample],
        token_counter: Callable[[Sequence[str]], list[int]],
        max_tokens: int = 510,
        overlap_tokens: int = 0,
        limit: int | None = None,
    ) -> None:
        self.windows: list[dict[str, Any]] = []
        for sample in islice(samples, limit):
            counts = token_counter(sample.words)
            for k, (start, end) in enumerate(window_ranges(counts, max_tokens, overlap_tokens)):
                self.windows.append(
                    {
                        "id": f"{sample.sample_id}-w{k}",
                        "page_id": sample.sample_id,
                        "split": sample.split,
                        "words": sample.words[start:end],
                        "boxes": sample.boxes[start:end],
                        "labels": sample.labels[start:end],
                        "image": None,
                        "word_range": (start, end),
                    }
                )

    @classmethod
    def from_split(
        cls,
        split: str,
        tokenizer: Any,
        max_tokens: int = 510,
        overlap_tokens: int = 0,
        limit: int | None = None,
    ) -> DocBankDataset:
        """Load a split of the frozen subset; ``tokenizer`` is the LayoutLMv3 fast tokenizer."""
        return cls(
            load_docbank_split(split),
            lambda words: count_word_tokens(words, tokenizer),
            max_tokens,
            overlap_tokens,
            limit,
        )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.windows[i]