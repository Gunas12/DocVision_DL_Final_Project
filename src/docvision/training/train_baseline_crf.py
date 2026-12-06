"""Train B1 on official CORD train; select checkpoints using validation entity F1."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from torch.utils.data import DataLoader

from docvision.data.cord import DEFAULT_ROOT, fingerprint, parse_ground_truth
from docvision.data.schema import LABEL2ID, LABELS
from docvision.evaluation.metrics import field_scores
from docvision.models.baseline_crf import BiLSTMCRF, build_vocab, collate, encode
from docvision.utils.seed import seed_everything
from docvision.utils.tracking import create_tracker

ROOT = Path(__file__).resolve().parents[3]


def read_split(root, split, manifest):
    if split not in ("train", "validation"):
        raise ValueError("B1 training accepts only train and validation")
    source = load_from_disk(str(root / split)).select_columns(["ground_truth"])
    ids = manifest["splits"][split]
    if len(source) != len(ids):
        raise ValueError(f"Unexpected receipt count for {split}")
    records = []
    for sample_id, row in zip(ids, source, strict=True):
        raw = row["ground_truth"]
        if fingerprint(raw) != manifest["fingerprints"][sample_id]:
            raise ValueError(f"Manifest mismatch: {sample_id}")
        gt = json.loads(raw)
        size = gt["meta"]["image_size"]
        parsed = parse_ground_truth(gt, size["width"], size["height"])
        if not parsed["words"]:
            raise ValueError(f"Empty receipt: {sample_id}")
        records.append((parsed["words"], parsed["labels"]))
    return records


def encode_records(records, vocab):
    return [(encode(words, vocab), torch.tensor([LABEL2ID[tag] for tag in tags]))
            for words, tags in records]


def fit(train, validation, config, folder, tracker, device, resume=False):
    seed = config["seed"]
    seed_everything(seed)
    vocab = build_vocab(train)
    train_set = encode_records(train, vocab)
    val = DataLoader(encode_records(validation, vocab), batch_size=config["batch_size"], collate_fn=collate)
    model = BiLSTMCRF(len(vocab) + 2, config["embedding_dim"], config["hidden_size"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    path = folder / "last.pt"
    start, step, best_f1 = 0, 0, -1.0
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["config"], state["vocab"], state["labels"]) != (config, vocab, LABELS):
            raise ValueError("Checkpoint configuration, vocabulary or labels differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, step, best_f1 = state["epoch"], state["step"], state["best_f1"]
    for epoch in range(start, config["epochs"]):
        model.train()
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True,
                            generator=generator, collate_fn=collate)
        for ids, tags in loader:
            optimizer.zero_grad()
            loss = model.loss(ids.to(device), tags.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            step += 1
        model.eval()
        predicted = [[LABELS[i] for i in sequence] for ids, _ in val
                     for sequence in model.decode(ids.to(device))]
        scores = field_scores([tags for _, tags in validation], predicted)
        score = scores["micro"]["f1"]
        tracker.log_metrics({"val_f1": score, "val_tag_exact_match": scores["document_tag_exact_match"]}, step)
        snapshot = {"model": model.state_dict(), "vocab": vocab, "labels": LABELS, "config": config,
                    "epoch": epoch + 1, "step": step, "validation": scores}
        if score > best_f1:
            best_f1 = score
            torch.save(snapshot, folder / "best.tmp")
            (folder / "best.tmp").replace(folder / "best.pt")
        torch.save(dict(snapshot, optimizer=optimizer.state_dict(), best_f1=best_f1), folder / "last.tmp")
        (folder / "last.tmp").replace(path)
        print(json.dumps({"epoch": epoch + 1, "step": step, "val_f1": score}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline_crf.yaml")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.seed is not None:
        config["seed"] = args.seed
    folder = args.output_dir or Path("checkpoints") / f"b1_seed{config['seed']}"
    manifest_path = ROOT / "data/splits/cord_split_v1.json"
    manifest = json.loads(manifest_path.read_text())
    train, validation = [read_split(args.data_root, split, manifest) for split in ("train", "validation")]
    folder.mkdir(parents=True, exist_ok=args.resume)
    tracker = create_tracker(config, folder)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        source_files = [ROOT / "src/docvision/models/baseline_crf.py", Path(__file__)]
        source_hash = hashlib.sha256(b"".join(p.read_bytes() for p in source_files)).hexdigest()
        tracker.log_params({"model": "B1", "b1_source_sha256": source_hash, "config": json.dumps(config), "seed": config["seed"],
                            "device": args.device, "git_commit": revision,
                            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                            "train_receipts": len(train), "validation_receipts": len(validation)})
        print(f"run_id={tracker.run_id}", flush=True)
        fit(train, validation, config, folder, tracker, args.device, args.resume)
    except BaseException:
        tracker.close("FAILED")
        raise
    tracker.close()


if __name__ == "__main__":
    main()
