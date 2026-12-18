"""Re-score three published LiLT checkpoints on the frozen CORD validation split."""

import argparse
import hashlib
import json
import os
import statistics
import tempfile
from pathlib import Path

from reproduce_b1 import prepare_data

from docvision.evaluation.evaluate import load_receipts, score_run, scorer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    parent = Path(os.environ.get("DOCVISION_CHECKPOINTS_DIR", ROOT / "checkpoints"))
    ref = json.loads((ROOT / "runs/m2_validation.json").read_text())
    checkpoints = []
    for run in ref["runs"]:
        seed = run["seed"]
        path = parent / f"lilt_seed{seed}" / "best"
        if not path.is_dir():
            path = parent / f"m2_lilt_cord_seed{seed}_best"
        weights = path / "model.safetensors"
        if not weights.is_file():
            parser.error(f"Extract the team LiLT seed-{seed} checkpoint under {parent}")
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != run["best_checkpoint_sha256"]:
            parser.error(
                f"LiLT seed-{seed} weight checksum differs from the published run"
            )
        checkpoints.append((run, path, digest))
    with tempfile.TemporaryDirectory() as scratch:
        data = args.data_root or ROOT / "data/raw/cord-v2"
        if args.data_root is None and not data.exists():
            data = Path(scratch) / "cord"
            prepare_data(data)
        docs = load_receipts(data, "validation", False)
        rows = []
        for run, path, digest in checkpoints:
            predict = scorer("M2", path, run["seed"], "cpu")
            scores = score_run(docs, predict, [])
            rows.append(
                {
                    "seed": run["seed"],
                    "weights_sha256": digest,
                    "field_f1": scores["micro"]["f1"],
                    "exact_match": scores["document_tag_exact_match"],
                    "matches": scores == run["validation"],
                }
            )
            del predict
    values = [r["field_f1"] for r in rows]
    result = {
        "split": "validation",
        "receipts": len(docs),
        "runs": rows,
        "mean_field_f1": statistics.mean(values),
        "sample_sd": statistics.stdev(values),
    }
    print(json.dumps(result, indent=2))
    return 0 if all(r["matches"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
