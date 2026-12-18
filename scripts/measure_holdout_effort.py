"""Simulate editable-cell corrections on the fixed noisy CORD validation holdout.

From the repository root, with PYTHONPATH=src, pass the extracted --base and
--retrained tagger directories and the --head NumPy archive (seed 13).
Inputs are produced by scripts/download_data.py and scripts/make_noisy_eval.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_from_disk

from docvision.data.augment import read_samples_jsonl
from docvision.data.cord import fingerprint
from docvision.evaluation.review_effort import compare_review_effort, review_effort
from docvision.models.layoutlmv3_tagger import load_tagger
from docvision.models.relation_head import load_head, weights_id
from docvision.pipeline.infer import _extraction_warnings
from docvision.postprocess.decode import structure
from docvision.validation.rules import validate


def reference(parsed):
    """Project clean CORD gt_parse into the UI's supported cells in annotated row order."""
    rows = parsed.get("menu", [])
    if isinstance(rows, dict):
        rows = [rows]
    menu = []
    for row in rows:
        item = {}
        for key, name in (
            ("nm", "name"),
            ("cnt", "qty"),
            ("unitprice", "unit_price"),
            ("price", "price"),
        ):
            if key in row:
                value = row[key]
                item[name] = " ".join(value) if isinstance(value, list) else value
        menu.append(item)
    doc = {"menu": menu}
    for key in ("subtotal", "tax", "service", "discount", "total"):
        section = "total" if key == "total" else "sub_total"
        doc[key] = parsed.get(section, {}).get(key + "_price")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "retrained", "head"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cord-v2"))
    parser.add_argument(
        "--noisy",
        type=Path,
        default=Path("data/processed/noisy_eval/validation_medium.jsonl"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs/review_effort.json")
    )
    args = parser.parse_args()
    split = json.loads(Path("runs/u5-retrain/split.json").read_text())
    relation = json.loads(Path("runs/u3-relation-lilt/validation.json").read_text())
    manifest = json.loads(Path("data/splits/cord_split_v1.json").read_text())
    ids = split["holdout_ids"]
    if (
        len(ids) != 50
        or len(set(ids)) != 50
        or set(ids).intersection(split["correction_ids"])
        or split["source"] != args.noisy.name
    ):
        raise ValueError(
            "Expected the published 50-receipt holdout, disjoint from corrections"
        )
    noisy = read_samples_jsonl(args.noisy)
    samples = {s.sample_id: s for s in noisy}
    if len(samples) != len(noisy):
        raise ValueError("Duplicate sample ID")
    validation = load_from_disk(str(args.data_root / "validation")).select_columns(
        ["ground_truth"]
    )
    refs = {}
    for key in ids:
        sample = samples[key]
        clean_id = manifest["splits"]["validation"][sample.index]
        raw = validation[sample.index]["ground_truth"]
        if (
            sample.split != "validation"
            or key != clean_id + "-noisy-medium"
            or fingerprint(raw) != manifest["fingerprints"][clean_id]
        ):
            raise ValueError(f"Receipt identity mismatch for {key}")
        refs[key] = reference(json.loads(raw)["gt_parse"])
    head = load_head(args.head)
    base_id, retrained_id = weights_id(args.base), weights_id(args.retrained)
    if head.tagger != base_id or base_id == retrained_id:
        raise ValueError(
            "Expected a head paired with the base checkpoint and a distinct retrained tagger"
        )
    cutoff = relation["seeds"]["13"]["review_tau"]
    if abs(relation["seeds"]["13"]["link_threshold"] - head.threshold) > 1e-6:
        raise ValueError(
            "Relation archive threshold differs from seed-13 validation selection"
        )
    stages = {
        name: [] for name in ("base_rows", "base_head_rules", "retrained_deployed")
    }
    for path, names in [
        (args.base, ("base_rows", "base_head_rules")),
        (args.retrained, ("retrained_deployed",)),
    ]:
        model = load_tagger(path)
        for key in ids:
            doc = samples[key]
            pred = model.predict(doc.words, doc.boxes, return_hidden=path == args.base)
            for name in names:
                grouping = (
                    {"hidden": pred["hidden"], "relation_head": head}
                    if name == "base_head_rules"
                    else {}
                )
                receipt = structure(
                    doc.words, doc.boxes, pred["labels"], pred["probs"], grouping
                ).to_dict()
                if name != "base_rows":
                    receipt["extraction_warnings"] = _extraction_warnings(
                        doc.words, doc.boxes, pred
                    )
                    receipt = validate(receipt, cutoff)
                else:
                    receipt.pop("needs_review", None)
                stages[name].append(
                    {"image_hash": key, "prediction": receipt, "correction": refs[key]}
                )
        del model
    result = {
        "simulated": True,
        "source": split["source"],
        "holdout_ids": ids,
        "reference": "Clean CORD gt_parse, projected to editable cells in annotated menu order; UI text comparison with leading/trailing whitespace stripped",
        "grouping": {
            "base_rows": "default row grouping",
            "base_head_rules": "paired seed-13 head",
            "retrained_deployed": "row fallback because retrained weights differ from the head's tagger",
        },
        "review_cutoff": cutoff,
        "head_link_threshold": head.threshold,
        "base_weights_id": base_id,
        "retrained_weights_id": retrained_id,
        "head_sha256": hashlib.sha256(args.head.read_bytes()).hexdigest(),
        "stages": {k: review_effort(v) for k, v in stages.items()},
        "fewer_edits_per_receipt": {},
    }
    for before, after in (
        ("base_rows", "base_head_rules"),
        ("base_head_rules", "retrained_deployed"),
        ("base_rows", "retrained_deployed"),
    ):
        result["fewer_edits_per_receipt"][before + "_to_" + after] = (
            compare_review_effort(stages[before], stages[after])[
                "fewer_edits_per_receipt"
            ]
        )
    result["paired_edits"] = [
        {
            "receipt": key,
            **{
                name: review_effort([rows[i]])["field_edits"]
                for name, rows in stages.items()
            },
        }
        for i, key in enumerate(ids)
    ]
    result["noisy_input_sha256"] = hashlib.sha256(args.noisy.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
