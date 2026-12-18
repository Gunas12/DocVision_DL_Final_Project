"""Compare the published B2 and LiLT seeds on identical noisy CORD validation receipts.

Run from the repo root with PYTHONPATH=src. Pass --checkpoints pointing to the
parent of the extracted checkpoint folders. Clean scores come from the published
validation exports; all three noisy levels are scored from model predictions.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from docvision.data.augment import LEVELS, add_ocr_noise, build_distractor_pool
from docvision.evaluation.error_analysis import ROOT, samples
from docvision.evaluation.evaluate import scorer
from docvision.evaluation.metrics import field_scores


def noisy_sets(data_root):
    manifest = json.loads((ROOT / "data/splits/cord_split_v1.json").read_text())
    pool = build_distractor_pool(list(samples(data_root, "train", manifest)))
    clean = list(samples(data_root, "validation", manifest))
    return {
        level: [add_ocr_noise(doc, cfg, 13, pool) for doc in clean]
        for level, cfg in LEVELS.items()
    }


def score_level(predict, docs):
    tags = [predict(d.words, d.boxes, None)["labels"] if d.words else [] for d in docs]
    return field_scores([d.labels for d in docs], tags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw/cord-v2")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/tagger_robustness.json"
    )
    args = parser.parse_args()
    jobs = []
    for model, family, prefix in [
        ("B2", "text_baseline", "b2_xlmr"),
        ("M2", "lilt", "m2_lilt"),
    ]:
        ref = json.loads((ROOT / f"runs/{model.lower()}_validation.json").read_text())
        for row in ref["runs"]:
            seed = row["seed"]
            path = args.checkpoints / f"{family}_seed{seed}/best"
            if not path.is_dir():
                path = args.checkpoints / f"{prefix}_cord_seed{seed}_best"
            with (path / "model.safetensors").open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != row["best_checkpoint_sha256"]:
                parser.error(f"Weight mismatch for {model} seed {seed}")
            jobs.append((model, row, path))
    docs = noisy_sets(args.data_root)
    runs = []
    for model, ref, path in jobs:
        predict = scorer(model, path, ref["seed"], args.device)
        by_level = {"clean": ref["validation"]}
        by_level.update(
            {level: score_level(predict, batch) for level, batch in docs.items()}
        )
        runs.append(
            {
                "model": model,
                "seed": ref["seed"],
                "weights_sha256": ref["best_checkpoint_sha256"],
                "scores": by_level,
            }
        )
        del predict
    summary = {}
    for level in ("clean", *LEVELS):
        by_model = {}
        for name in ("M2", "B2"):
            values = [
                r["scores"][level]["micro"]["f1"] for r in runs if r["model"] == name
            ]
            by_model[name] = {
                "mean_f1": statistics.mean(values),
                "sample_sd": statistics.stdev(values),
            }
        summary[level] = {
            **by_model,
            "m2_minus_b2_points": 100
            * (by_model["M2"]["mean_f1"] - by_model["B2"]["mean_f1"]),
        }
    result = {
        "split": "validation",
        "receipts": len(next(iter(docs.values()))),
        "noise_seed": 13,
        "clean_source": "Published validation exports",
        "summary": summary,
        "runs": runs,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
