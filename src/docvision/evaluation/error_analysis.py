"""Compare B0 and B1 on clean and simulated noisy CORD validation receipts."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from datasets import load_from_disk

from docvision.data.augment import LEVELS, add_ocr_noise, build_distractor_pool
from docvision.data.cord import CordSample, fingerprint, parse_ground_truth
from docvision.data.schema import LABELS
from docvision.evaluation.metrics import field_scores
from docvision.models.baseline_crf import BiLSTMCRF, encode
from docvision.models.rule_baseline import predict

ROOT = Path(__file__).resolve().parents[3]


def samples(root, split, manifest):
    if split not in ("train", "validation"):
        raise ValueError("Validation analysis accepts only train and validation")
    dataset = load_from_disk(str(root / split)).select_columns(["ground_truth"])
    for index, (sample_id, row) in enumerate(zip(manifest["splits"][split], dataset, strict=True)):
        raw = row["ground_truth"]
        if fingerprint(raw) != manifest["fingerprints"][sample_id]:
            raise ValueError(f"Receipt fingerprint mismatch: {sample_id}")
        gt = json.loads(raw)
        size = gt["meta"]["image_size"]
        parsed = parse_ground_truth(gt, size["width"], size["height"])
        yield CordSample(sample_id, split, index, size["width"], size["height"], **parsed)


def summarize(documents, predictions):
    result = field_scores([d.labels for d in documents], predictions)
    errors = []
    for document, labels in zip(documents, predictions, strict=True):
        counts = field_scores([document.labels], [labels])["micro"]
        missed = counts["support"] - counts["correct"]
        extra = counts["predicted"] - counts["correct"]
        if missed or extra:
            errors.append({"receipt": document.sample_id, "missed": missed, "extra": extra})
    result["largest_error_counts"] = sorted(
        errors, key=lambda r: (-(r["missed"] + r["extra"]), r["receipt"])
    )[:5]
    return result


def analyze(data_root, checkpoints):
    manifest = json.loads((ROOT / "data/splits/cord_split_v1.json").read_text())
    pool = build_distractor_pool(list(samples(data_root, "train", manifest)))
    clean = list(samples(data_root, "validation", manifest))
    conditions = {"clean": clean}
    for level, params in LEVELS.items():
        conditions[level] = [add_ocr_noise(s, params, 13, pool) for s in clean]
    result = {"split": "validation", "receipts": len(clean), "noise_seed": 13, "B0": {}, "B1": {}}
    for level, docs in conditions.items():
        result["B0"][level] = summarize(docs, [predict(d.words, d.boxes)["labels"] for d in docs])
    reference = json.loads((ROOT / "runs/b1_validation.json").read_text())
    for run in reference["runs"]:
        seed = run["seed"]
        path = checkpoints / f"b1_seed{seed}" / "best.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != run["best_checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch for seed {seed}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        config = state["config"]
        model = BiLSTMCRF(len(state["vocab"]) + 2, config["embedding_dim"], config["hidden_size"])
        model.load_state_dict(state["model"])
        model.eval()
        by_level = {}
        for level, docs in conditions.items():
            predicted = []
            for doc in docs:
                if doc.words:
                    ids = encode(doc.words, state["vocab"]).unsqueeze(0)
                    predicted.append([LABELS[i] for i in model.decode(ids)[0]])
                else:
                    predicted.append([])
            by_level[level] = summarize(docs, predicted)
        if by_level["clean"]["micro"] != run["validation"]["micro"]:
            raise ValueError(f"Clean counts disagree with published seed {seed}")
        result["B1"][seed] = by_level
    summary = {}
    for level in conditions:
        values = [run[level]["micro"]["f1"] for run in result["B1"].values()]
        summary[level] = {"b0_f1": result["B0"][level]["micro"]["f1"],
                          "b1_mean_f1": statistics.mean(values), "b1_sample_sd": statistics.stdev(values)}
    result["summary"] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw/cord-v2")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/baseline_robustness.json")
    args = parser.parse_args()
    result = analyze(args.data_root, args.checkpoints)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
