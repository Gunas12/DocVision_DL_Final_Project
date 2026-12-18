"""Retrain B1 on CPU and check its published CORD validation scores."""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORD = "naver-clova-ix/cord-v2"
REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"


def prepare_data(destination):
    """Fetch only ground-truth columns for the official train and validation splits."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for split in ("train", "validation"):
        pattern = f"datasets/{CORD}@{REVISION}/data/{split}-*.parquet"
        shards = sorted(fs.glob(pattern))
        if not shards:
            raise FileNotFoundError(pattern)
        tables = []
        for shard in shards:
            with fs.open(shard, "rb", block_size=65536) as stream:
                tables.append(pq.ParquetFile(stream).read(columns=["ground_truth"]))
        Dataset(pa.concat_tables(tables)).save_to_disk(str(destination / split))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Prepared CORD directory containing train and validation")
    args = parser.parse_args()
    import torch

    reference = json.loads((ROOT / "runs/b1_validation.json").read_text())
    parent = ROOT / "checkpoints"
    parent.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="reproduce-b1-", dir=parent))
    print(f"Reproduction output: {output}", flush=True)
    started = time.monotonic()
    data = args.data_root or ROOT / "data/raw/cord-v2"
    if args.data_root is None and not data.exists():
        data = output / "annotations"
        prepare_data(data)
    env = os.environ.copy()
    env.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{output / 'tracking.db'}")
    results = []
    for published in reference["runs"]:
        seed = published["seed"]
        folder = output / f"seed{seed}"
        subprocess.run([sys.executable, "-m", "docvision.training.train_baseline_crf",
                        "--seed", str(seed), "--device", "cpu", "--data-root", str(data),
                        "--output-dir", str(folder)], check=True, cwd=ROOT, env=env)
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        scores = checkpoint["validation"]
        expected = published["validation"]
        observed = {"field_f1": scores["micro"]["f1"], "exact_match": scores["document_tag_exact_match"]}
        target = {"field_f1": expected["micro"]["f1"], "exact_match": expected["document_tag_exact_match"]}
        matches = all(math.isclose(observed[k], target[k], abs_tol=1e-9, rel_tol=0) for k in target)
        results.append({"seed": seed, "best_epoch": checkpoint["epoch"], "observed": observed,
                        "reference": target, "matches": matches})
    summary = {"runs": results, "mean_field_f1": statistics.mean(r["observed"]["field_f1"] for r in results),
               "elapsed_seconds": round(time.monotonic() - started, 1),
               "matches_reference": all(r["matches"] for r in results)}
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["matches_reference"] else 1


if __name__ == "__main__":
    sys.exit(main())
