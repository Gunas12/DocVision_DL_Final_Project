"""Simulate reviewer corrections on half of CORD validation; keep the other half for scoring.

A tagger predicts the correction half. Where its labels are wrong, the annotated fields are
stored as the correction a perfect reviewer would make. Review effort must be measured on the
holdout half only, with the same documents before and after fine-tuning.

Usage:
    python -m docvision.feedback.simulate --tagger <LiLT checkpoint> \\
        --samples data/processed/noisy_eval/validation_medium.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from docvision.data.cord import CordSample, load_cord_split
from docvision.feedback.store import store_correction
from docvision.postprocess.decode import decode, structure

DEFAULT_OUTPUT = Path("data/feedback/simulated.jsonl")
DEFAULT_SPLIT = Path("runs/u5-retrain/split.json")


def split_ids(samples: Iterable[CordSample], seed: int) -> tuple[list[str], list[str]]:
    """Shuffle once and cut in half: (correction ids, holdout ids)."""
    samples = list(samples)
    if any(sample.split != "validation" for sample in samples):
        raise ValueError("Corrections may only be simulated on the validation split")
    ids = sorted(sample.sample_id for sample in samples)
    random.Random(seed).shuffle(ids)
    half = len(ids) // 2
    return sorted(ids[:half]), sorted(ids[half:])


def simulate_correction(
    sample: CordSample, prediction: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return (prediction, correction) documents, or None if there is nothing to store."""
    if prediction["labels"] == sample.labels:
        return None
    certain = [1.0] * len(sample.words)
    corrected = structure(sample.words, sample.boxes, sample.labels, certain)
    gold = decode(sample.words, sample.boxes, sample.labels, certain)
    # A document holds one total, one tax, and so on. Receipts that print a field twice
    # cannot be expressed as a correction without losing a label.
    if len(gold) != _count_fields(corrected.to_dict()):
        return None
    predicted = structure(
        sample.words, sample.boxes, prediction["labels"], prediction["probs"]
    ).to_dict()
    predicted["ocr"] = {"words": sample.words, "boxes": sample.boxes}
    return predicted, corrected.to_dict()


def _count_fields(document: dict[str, Any]) -> int:
    fields = [value for item in document["menu"] for value in item.values()]
    fields += [document[key] for key in ("subtotal", "tax", "service", "discount", "total")]
    return sum(value is not None for value in fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tagger", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw/cord-v2"))
    parser.add_argument("--samples", type=Path, help="Noisy validation JSONL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists. Remove it or choose another --output.")

    from docvision.data.augment import read_samples_jsonl
    from docvision.models.layoutlmv3_tagger import load_tagger

    samples = (
        read_samples_jsonl(args.samples)
        if args.samples
        else list(load_cord_split("validation", args.data))
    )
    correction_ids, holdout_ids = split_ids(samples, args.seed)
    tagger = load_tagger(args.tagger, device=args.device)
    selected, stored = set(correction_ids), 0
    for sample in samples:
        if sample.sample_id not in selected:
            continue
        pair = simulate_correction(sample, tagger.predict(sample.words, sample.boxes))
        if pair:
            store_correction(sample.sample_id, *pair, path=args.output)
            stored += 1
    args.split_file.parent.mkdir(parents=True, exist_ok=True)
    args.split_file.write_text(
        json.dumps(
            {
                "source": args.samples.name if args.samples else "validation (clean)",
                "seed": args.seed,
                "simulated": True,
                "corrections_stored": stored,
                "correction_ids": correction_ids,
                "holdout_ids": holdout_ids,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{stored} corrections in {args.output}; holdout: {len(holdout_ids)} documents")


if __name__ == "__main__":
    main()
