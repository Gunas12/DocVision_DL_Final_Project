"""Training CLI; run with PYTHONPATH=src. Image decoding is deferred to indexing."""

import argparse
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from docvision.data.cord import CordSample, parse_ground_truth
from docvision.data.dataset import CordDataset, DocBankDataset
from docvision.data.docbank import DEFAULT_MANIFEST, DEFAULT_ZIP, DOCBANK_LABELS
from docvision.data.schema import LABELS
from docvision.models.layoutlmv3_tagger import (
    LayoutLMv3Tagger,
    _reject_test_split,
    load_config,
    load_tagger,
)
from docvision.models.lilt_tagger import LiltTagger
from docvision.models.text_baseline import TextBaselineTagger
from docvision.training.trainer import Trainer


class LazyRecords(Sequence):
    """Expose cheap metadata for Trainer checks; slices decode only their batch."""

    def __init__(self, metadata, image_loader=None):
        self.metadata, self.image_loader = list(metadata), image_loader
        for record in self.metadata:
            _reject_test_split(record)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        record = dict(self.metadata[index])
        record["image"] = self.image_loader(record) if self.image_loader else None
        return record


def _split(split):
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation are allowed; the test split is reserved")


def _text_cord_dataset(split, root, source=None):
    """Reuse the official parser, selecting ground truth before any image access."""
    _split(split)
    if source is None:
        from datasets import load_from_disk
        source = load_from_disk(str(root))[split]
    samples = []
    for i, example in enumerate(source.select_columns(["ground_truth"])):
        gt = json.loads(example["ground_truth"])
        size = gt.get("meta", {}).get("image_size", {})
        if not size.get("width") or not size.get("height"):
            raise ValueError("Text-only CORD requires ground_truth.meta.image_size width/height")
        width, height = size["width"], size["height"]
        samples.append(CordSample(f"cord-{split}-{i:04d}", split, i, width, height,
                                  **parse_ground_truth(gt, width, height)))
    return CordDataset(samples)


def cord_records(split, root, use_images=True, *, text_only=False):
    """Use user#1's official split and string labels; retain no decoded images."""
    _split(split)
    dataset = _text_cord_dataset(split, root) if text_only else CordDataset.from_split(split, root, load_images=use_images)
    metadata = [{"words": s.words, "boxes": s.boxes, "labels": s.labels, "group_ids": s.group_ids,
                 "split": s.split, "index": s.index, "id": s.sample_id} for s in dataset.samples]
    loader = (lambda r: dataset.image_loader(r["index"])) if dataset.image_loader else None
    return LazyRecords(metadata, loader)


def jsonl_records(path, split, use_images=True):
    """Read string-label metadata; image_path is relative to its JSONL file."""
    _split(split)
    path = Path(path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for record in records:
        record.setdefault("split", split)
        record.setdefault("group_ids", [-1] * len(record["words"]))
        if any(not isinstance(label, str) for label in record["labels"]):
            raise ValueError("JSONL labels must be BIO strings")
        if use_images and not record.get("image_path"):
            raise ValueError("JSONL needs image_path unless --no_images is set")

    def image_loader(record):
        with Image.open(path.parent / record["image_path"]) as image:
            return image.convert("RGB")

    return LazyRecords(records, image_loader if use_images else None)


def docbank_records(split, tokenizer, max_length=512, limit=None):
    """Delegate all word windows to user#1; no overlap means one vote per word."""
    _split(split)
    started = time.perf_counter()
    if max_length < 3 or (limit is not None and limit < 1):
        raise ValueError("DocBank requires max_length >= 3 and a positive page limit")
    dataset = DocBankDataset.from_split(split, tokenizer, max_tokens=max_length - 2,
                                       overlap_tokens=0, limit=limit)
    pages = len({record["page_id"] for record in dataset.windows})
    print(f"loaded {split}: pages={pages}, windows={len(dataset)}, loading_seconds={time.perf_counter() - started:.3f}", flush=True)
    return LazyRecords(dataset.windows)


def docbank_metrics(gold, predicted):
    """Word-count F1 across all 13 classes (absent classes score zero), not area F1."""
    if len(gold) != len(predicted):
        raise ValueError("One prediction sequence is required per window")
    gold_counts, predicted_counts, correct = Counter(), Counter(), Counter()
    for expected, actual in zip(gold, predicted):
        if len(expected) != len(actual):
            raise ValueError("One DocBank prediction is required per word")
        for truth, guess in zip(expected, actual):
            if truth not in DOCBANK_LABELS or guess not in DOCBANK_LABELS:
                raise ValueError("Unknown DocBank class")
            gold_counts[truth] += 1
            predicted_counts[guess] += 1
            correct[truth] += truth == guess
    per_class = {label: 2 * correct[label] / (gold_counts[label] + predicted_counts[label])
                 if gold_counts[label] + predicted_counts[label] else 0.0 for label in DOCBANK_LABELS}
    macro = sum(per_class.values()) / len(DOCBANK_LABELS)
    micro = sum(correct.values()) / sum(gold_counts.values()) if gold_counts else 0.0
    return {"val_f1": macro, "val_macro_f1": macro, "val_micro_f1": micro,
            **{f"val_f1_{label}": value for label, value in per_class.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overfit_n", type=int)
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--limit", type=int, help="DocBank pages per split; overfit_n still counts windows")
    parser.add_argument("--data_root", type=Path, default=Path("data") / "raw" / "cord-v2")
    parser.add_argument("--no_images", action="store_true")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--train_jsonl", type=Path)
    parser.add_argument("--val_jsonl", type=Path)
    parser.add_argument("--override", nargs="+", action="extend", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.override)
    dataset = config.get("dataset", "cord")
    defaults = DOCBANK_LABELS if dataset == "docbank" else LABELS
    config["labels"] = list(defaults) if config.get("labels") is None else config["labels"]
    config["seed"] = config.get("seed", 13) if args.seed is None else args.seed
    if config.get("num_workers", 0) != 0:
        raise ValueError("num_workers must remain 0; Windows worker spawning has not been validated")
    models = {"layoutlmv3": LayoutLMv3Tagger, "text_baseline": TextBaselineTagger, "lilt": LiltTagger}
    name = config["model"]["name"]
    if dataset == "docbank" and (name != "layoutlmv3" or args.train_jsonl or args.val_jsonl):
        raise ValueError("DocBank requires layoutlmv3 and DocBankDataset windowing, without JSONL inputs")
    if args.limit is not None and (dataset != "docbank" or args.limit < 1):
        raise ValueError("--limit requires dataset docbank and a positive page count")
    if name not in models:
        raise ValueError(f"Unsupported tagger family: {name}")
    if dataset not in ("cord", "docbank") and not args.train_jsonl:
        raise ValueError("Non-CORD datasets require --train_jsonl / --val_jsonl")
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    config.setdefault("ablation", {})["use_image"] = config.get("ablation", {}).get("use_image", True) and not args.no_images
    if name == "text_baseline":
        config["ablation"].update(use_image=False, use_layout=False)
    if getattr(models[name], "use_image", None) is False:
        if config["ablation"]["use_image"]:
            logging.getLogger(__name__).warning("Selected tagger ignores use_image=true; images are unsupported")
        config["ablation"]["use_image"] = False
    if dataset == "docbank":
        config["ablation"]["use_image"] = False
    use_images = config["ablation"]["use_image"]
    suffix = f"_overfit{args.overfit_n}" if args.overfit_n is not None else ""
    if args.limit is not None:
        suffix += f"_limit{args.limit}"
    directory = (args.output_dir or Path(config.get("output_dir", "checkpoints"))) / f"{args.config.stem}_seed{config['seed']}{suffix}"
    config["output_dir"] = str(directory.resolve())
    config["data"] = {"root": str(args.data_root), "train_jsonl": str(args.train_jsonl) if args.train_jsonl else None,
                      "val_jsonl": str(args.val_jsonl) if args.val_jsonl else None, "overfit_n": args.overfit_n}
    if dataset == "docbank":
        config["data"] = {"zip": str(DEFAULT_ZIP), "manifest": str(DEFAULT_MANIFEST), "limit": args.limit,
                          "overfit_n": args.overfit_n, "overlap_tokens": 0}
    print(f"run_dir: {config['output_dir']}", flush=True)
    if bool(args.train_jsonl) != bool(args.val_jsonl) and not (args.train_jsonl and args.overfit_n):
        raise ValueError("Provide both --train_jsonl and --val_jsonl, or use training JSONL with --overfit_n")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    checkpoint = directory / "last" if args.resume == "auto" else Path(args.resume) if args.resume else None
    if args.resume == "auto" and not (checkpoint / "trainer_state.pt").is_file():
        checkpoint = directory / ".last.previous"
    tagger = load_tagger(checkpoint, args.device) if checkpoint and (checkpoint / "trainer_state.pt").is_file() else models[name](config, device=args.device)
    if list(tagger.id2label.values()) != config["labels"]:
        raise ValueError("Checkpoint labels must match the requested config labels")

    def records(split):
        if dataset == "docbank":
            return docbank_records(split, tagger.tokenizer, config["max_length"], args.limit)
        path = args.train_jsonl if split == "train" else args.val_jsonl
        return jsonl_records(path, split, use_images) if path else cord_records(split, args.data_root, use_images, text_only=not use_images)

    print("loading training records...", flush=True)
    train = records("train")
    if args.overfit_n is not None:
        if not 1 <= args.overfit_n <= len(train):
            raise ValueError("overfit_n must be between 1 and the number of training documents")
        train = LazyRecords(train.metadata[:args.overfit_n], train.image_loader)
        validation = train
    else:
        print("loading validation records...", flush=True)
        validation = records("validation")
    trainer = Trainer(tagger, train, validation, config, device=args.device, overwrite=args.overwrite,
                      metric_fn=docbank_metrics if dataset == "docbank" else None)
    trainer.fit(resume=args.resume)
    return trainer


if __name__ == "__main__":
    main()
