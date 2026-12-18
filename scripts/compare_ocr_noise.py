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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--lilt-only",
        action="store_true",
        help="Save LiLT scores while B2 is unavailable",
    )
    mode.add_argument(
        "--lilt-results",
        type=Path,
        help="Reuse a LiLT-only export on identical noisy inputs",
    )
    args = parser.parse_args()
    if args.lilt_only and args.output == ROOT / "runs/tagger_robustness.json":
        args.output = ROOT / "runs/lilt_robustness.json"
    docs = noisy_sets(args.data_root)
    noise_hash = hashlib.sha256(
        json.dumps(
            {level: [vars(doc) for doc in batch] for level, batch in docs.items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    runs = []
    if args.lilt_results:
        cached = json.loads(args.lilt_results.read_text())
        if (
            cached["noise_input_sha256"] != noise_hash
            or cached["split"] != "validation"
        ):
            parser.error("Cached LiLT inputs differ")
        runs = cached["runs"]
        if sorted((r["model"], r["seed"]) for r in runs) != [
            ("M2", s) for s in (13, 42, 2024)
        ]:
            parser.error("Expected the three LiLT seeds")
    jobs = []
    for model, family, prefix in [
        ("B2", "text_baseline", "b2_xlmr"),
        ("M2", "lilt", "m2_lilt"),
    ]:
        ref = json.loads((ROOT / f"runs/{model.lower()}_validation.json").read_text())
        if model == "B2" and args.lilt_only:
            continue
        for row in ref["runs"]:
            if model == "M2" and args.lilt_results:
                saved = next(r for r in runs if r["seed"] == row["seed"])
                if (
                    saved["weights_sha256"] != row["best_checkpoint_sha256"]
                    or saved["scores"]["clean"] != row["validation"]
                ):
                    parser.error("Cached LiLT checkpoint or clean scores differ")
                continue
            seed = row["seed"]
            path = args.checkpoints / f"{family}_seed{seed}/best"
            if not path.is_dir():
                path = args.checkpoints / f"{prefix}_cord_seed{seed}_best"
            with (path / "model.safetensors").open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != row["best_checkpoint_sha256"]:
                parser.error(f"Weight mismatch for {model} seed {seed}")
            jobs.append((model, row, path))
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
        for name in ("M2",) if args.lilt_only else ("M2", "B2"):
            values = [
                r["scores"][level]["micro"]["f1"] for r in runs if r["model"] == name
            ]
            by_model[name] = {
                "mean_f1": statistics.mean(values),
                "sample_sd": statistics.stdev(values),
            }
        summary[level] = by_model
        if "B2" in by_model:
            summary[level]["m2_minus_b2_points"] = 100 * (
                by_model["M2"]["mean_f1"] - by_model["B2"]["mean_f1"]
            )
    result = {
        "split": "validation",
        "receipts": len(next(iter(docs.values()))),
        "noise_seed": 13,
        "noise_input_sha256": noise_hash,
        "clean_source": "Published validation exports",
        "summary": summary,
        "runs": sorted(runs, key=lambda row: (row["model"], row["seed"])),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
