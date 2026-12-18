"""Time the same warm infer() call as the receipt-image demo, including OCR."""

import argparse
import hashlib
import json
import os
import platform
import statistics
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from benchmark_latency import ROOT, cpu_name, peak_rss_mib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/demo_cpu_latency.json"
    )
    args = parser.parse_args()
    os.environ.update(
        DOCVISION_MODEL_NAME="lilt",
        DOCVISION_MODEL_DIR_LILT=str(args.checkpoint.resolve()),
        DOCVISION_RELATION_HEAD=str(args.head.resolve()),
        DOCVISION_OCR_BACKEND="easyocr",
    )
    import torch

    from docvision.models.relation_head import load_head, weights_id
    from docvision.ocr.engine import OCREngine
    from docvision.pipeline.infer import infer

    torch.set_num_threads(1)
    tagger_id = weights_id(args.checkpoint)
    if not args.head.is_file() or load_head(args.head).tagger != tagger_id:
        raise ValueError("Supply the relation head trained on this checkpoint")
    tau = json.loads((ROOT / "runs/u3-relation-lilt/validation.json").read_text())[
        "seeds"
    ]["13"]["review_tau"]
    images = [
        (f"cord_val_{i}.jpg", (ROOT / f"demo_receipts/cord_val_{i}.jpg").read_bytes())
        for i in range(10)
    ]
    engine = OCREngine("easyocr")

    def extract(contents):
        return infer(
            contents, ocr_engine=engine, model_name="lilt", confidence_threshold=tau
        )

    extract(images[0][1])
    calls = []
    for filename, contents in images:
        start = perf_counter_ns()
        result = extract(contents)
        elapsed_ms = (perf_counter_ns() - start) / 1e6
        if not result["ocr"]["words"] or result["ocr"]["engine"]["active"] != "easyocr":
            raise ValueError(f"No EasyOCR words on {filename}")
        calls.append(
            {"file": filename, "ms": elapsed_ms, "words": len(result["ocr"]["words"])}
        )
    timings = [call["ms"] for call in calls]
    report = {
        "scope": "Warm UI infer() call from JPEG bytes through OCR, tagging, grouping and validation",
        "excludes": "startup, browser rendering, upload and human review",
        "cpu": cpu_name(),
        "os": platform.system(),
        "torch_threads": torch.get_num_threads(),
        "versions": {
            pkg: version(pkg)
            for pkg in ("torch", "torchvision", "transformers", "easyocr")
        },
        "base_weights_id": tagger_id,
        "head_sha256": hashlib.sha256(args.head.read_bytes()).hexdigest(),
        "review_tau": tau,
        "warmup_calls": 1,
        "calls": calls,
        "p50_ms": statistics.median(timings),
        "p95_ms": statistics.quantiles(timings, n=100, method="inclusive")[94],
        "process_peak_rss_mib": peak_rss_mib(),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
