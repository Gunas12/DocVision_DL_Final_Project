"""Training CLI; run with PYTHONPATH=src. Image decoding is deferred to indexing."""

import argparse
import json
import logging
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from docvision.data.cord import CordSample, parse_ground_truth
from docvision.data.dataset import CordDataset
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overfit_n", type=int)
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--data_root", type=Path, default=Path("data") / "raw" / "cord-v2")
    parser.add_argument("--no_images", action="store_true")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--train_jsonl", type=Path)
    parser.add_argument("--val_jsonl", type=Path)
    parser.add_argument("--override", nargs="+", action="extend", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.override)
    config["labels"] = list(LABELS) if config.get("labels") is None else config["labels"]
    config["seed"] = config.get("seed", 13) if args.seed is None else args.seed
    if config.get("num_workers", 0) != 0:
        raise ValueError("num_workers must remain 0; Windows worker spawning has not been validated")
    models = {"layoutlmv3": LayoutLMv3Tagger, "text_baseline": TextBaselineTagger, "lilt": LiltTagger}
    name = config["model"]["name"]
    if name not in models:
        raise ValueError(f"Unsupported tagger family: {name}")
    if config.get("dataset", "cord") != "cord" and not args.train_jsonl:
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
    use_images = config["ablation"]["use_image"]
    suffix = f"_overfit{args.overfit_n}" if args.overfit_n is not None else ""
    directory = (args.output_dir or Path(config.get("output_dir", "checkpoints"))) / f"{args.config.stem}_seed{config['seed']}{suffix}"
    config["output_dir"] = str(directory.resolve())
    config["data"] = {"root": str(args.data_root), "train_jsonl": str(args.train_jsonl) if args.train_jsonl else None,
                      "val_jsonl": str(args.val_jsonl) if args.val_jsonl else None, "overfit_n": args.overfit_n}
    print(f"run_dir: {config['output_dir']}", flush=True)
    if bool(args.train_jsonl) != bool(args.val_jsonl) and not (args.train_jsonl and args.overfit_n):
        raise ValueError("Provide both --train_jsonl and --val_jsonl, or use training JSONL with --overfit_n")
    print("loading training records...", flush=True)
    train = jsonl_records(args.train_jsonl, "train", use_images) if args.train_jsonl else cord_records("train", args.data_root, use_images, text_only=not use_images)
    if args.overfit_n is not None:
        if not 1 <= args.overfit_n <= len(train):
            raise ValueError("overfit_n must be between 1 and the number of training documents")
        train = LazyRecords(train.metadata[:args.overfit_n], train.image_loader)
        validation = train
    else:
        print("loading validation records...", flush=True)
        validation = jsonl_records(args.val_jsonl, "validation", use_images) if args.val_jsonl else cord_records("validation", args.data_root, use_images, text_only=not use_images)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    checkpoint = directory / "last" if args.resume == "auto" else Path(args.resume) if args.resume else None
    if args.resume == "auto" and not (checkpoint / "trainer_state.pt").is_file():
        checkpoint = directory / ".last.previous"
    tagger = load_tagger(checkpoint, args.device) if checkpoint and (checkpoint / "trainer_state.pt").is_file() else models[name](config, device=args.device)
    if list(tagger.id2label.values()) != config["labels"]:
        raise ValueError("Checkpoint labels must match the requested config labels")
    trainer = Trainer(tagger, train, validation, config, device=args.device, overwrite=args.overwrite)
    trainer.fit(resume=args.resume)
    return trainer


if __name__ == "__main__":
    main()
