"""Benchmark warm field tagging on fingerprint-verified CORD validation receipts."""
import argparse
import hashlib
import json
import multiprocessing
import platform
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docvision.data.cord import fingerprint, parse_ground_truth
from docvision.data.schema import LABELS
from docvision.evaluation.metrics import field_scores
from docvision.models import rule_baseline


def validation_records(root):
    from datasets import load_from_disk

    source = load_from_disk(str(root / "validation")).select_columns(["ground_truth"])
    manifest = json.loads((ROOT / "data/splits/cord_split_v1.json").read_text())
    records = []
    for key, row in zip(manifest["splits"]["validation"], source, strict=True):
        raw = row["ground_truth"]
        if fingerprint(raw) != manifest["fingerprints"][key]:
            raise ValueError(f"Validation fingerprint mismatch: {key}")
        gt = json.loads(raw)
        size = gt["meta"]["image_size"]
        records.append(parse_ground_truth(gt, size["width"], size["height"]))
    return records


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def peak_rss_mib():
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    if sys.platform == "darwin":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    return None


def measure(model_name, records, checkpoint, reference, device, repeats):
    context = nullcontext()
    metadata = {"device": "cpu", "learned_parameters": 0, "checkpoint_bytes": 0}
    if model_name == "B0":
        def predict(row):
            return rule_baseline.predict(row["words"], row["boxes"])["labels"]
    elif model_name in ("B2", "M1", "M2"):
        import torch

        from docvision.evaluation.evaluate import scorer

        with (checkpoint / "model.safetensors").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != reference["best_checkpoint_sha256"]:
            raise ValueError(f"{model_name} checkpoint differs from the published seed-13 weights")
        torch.set_num_threads(1)
        tag = scorer(model_name, checkpoint, 13, device)
        metadata.pop("learned_parameters")
        metadata["checkpoint_bytes"] = (checkpoint / "model.safetensors").stat().st_size
        metadata.update(device=device, torch=str(torch.__version__), torch_cpu_threads=1,
                        checkpoint_sha256=digest)
        if device == "cuda":
            metadata["gpu"] = torch.cuda.get_device_name()

        def predict(row):
            labels = tag(row["words"], row["boxes"], row.get("image"))["labels"]
            if device == "cuda":
                torch.cuda.synchronize()
            return labels
    else:
        import torch

        from docvision.models.baseline_crf import BiLSTMCRF, encode

        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != reference["best_checkpoint_sha256"]:
            raise ValueError("B1 checkpoint differs from published seed 13")
        torch.set_num_threads(1)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = state["config"]
        model = BiLSTMCRF(len(state["vocab"]) + 2, cfg["embedding_dim"], cfg["hidden_size"])
        model.load_state_dict(state["model"])
        model.to(device).eval()
        context = torch.inference_mode()
        metadata.update(device=device, torch=str(torch.__version__), torch_cpu_threads=torch.get_num_threads(),
                        learned_parameters=sum(p.numel() for p in model.parameters()),
                        checkpoint_bytes=checkpoint.stat().st_size, checkpoint_sha256=digest)
        if device == "cuda":
            metadata["gpu"] = torch.cuda.get_device_name()

        def predict(row):
            ids = encode(row["words"], state["vocab"]).unsqueeze(0).to(device)
            tags = [LABELS[i] for i in model.decode(ids)[0]]
            if device == "cuda":
                torch.cuda.synchronize()
            return tags

    samples_ms = []
    predicted = [None] * len(records)
    with context:
        for row in records[:10]:
            predict(row)
        for repeat in range(repeats):
            order = list(range(len(records)))
            random.Random(13 + repeat).shuffle(order)
            for index in order:
                start = perf_counter_ns()
                tags = predict(records[index])
                elapsed = perf_counter_ns() - start
                samples_ms.append(elapsed / 1e6)
                predicted[index] = tags
    counts = field_scores([r["labels"] for r in records], predicted)["micro"]
    if model_name != "B0" and counts != reference["validation"]["micro"]:
        raise ValueError("Timed predictions differ from the validation reference")
    return dict(metadata, calls=len(samples_ms), p50_ms=statistics.median(samples_ms),
                p95_ms=statistics.quantiles(samples_ms, n=100, method="inclusive")[94],
                process_peak_rss_mib=peak_rss_mib(), entity_counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw/cord-v2")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/b1_seed13/best.pt")
    taggers = parser.add_mutually_exclusive_group()
    taggers.add_argument("--m1-checkpoint", type=Path, help="Benchmark seed-13 LayoutLMv3 with page images")
    taggers.add_argument("--b2-checkpoint", type=Path, help="Benchmark seed-13 text-only XLM-R")
    taggers.add_argument("--lilt-checkpoint", type=Path, help="Benchmark only the published seed-13 LiLT tagger")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Learned tagger device; B0 always uses CPU")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Defaults to a separate results file for each benchmark")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.m1_checkpoint:
        from docvision.evaluation.evaluate import load_receipts

        records = load_receipts(args.data_root, "validation", images=True)
    else:
        records = validation_records(args.data_root)
    choices = {"M1": args.m1_checkpoint, "M2": args.lilt_checkpoint, "B2": args.b2_checkpoint}
    selected = next((name for name, path in choices.items() if path), None)
    checkpoint = choices[selected] if selected else args.checkpoint
    reference_name = f"{(selected or 'B1').lower()}_validation.json"
    published = json.loads((ROOT / "runs" / reference_name).read_text())
    reference = next(run for run in published["runs"] if run["seed"] == 13)
    result = {"split": "validation", "receipts": len(records), "batch_size": 1, "repeats": args.repeats,
              "warmup_calls": 10, "cpu": cpu_name(), "os": platform.system(), "python": platform.python_version()}
    for name in ((selected,) if selected else ("B0", "B1")):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            result[name] = pool.submit(measure, name, records, checkpoint, reference,
                                       args.device, args.repeats).result()
    prefix = {"M1": "layoutlmv3", "M2": "lilt", "B2": "xlmr"}.get(selected)
    filename = f"{prefix}_latency_{args.device}.json" if prefix else "baseline_latency.json"
    output = args.output or ROOT / "runs" / filename
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
