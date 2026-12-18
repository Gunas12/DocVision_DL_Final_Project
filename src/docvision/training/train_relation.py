"""Train on official train only. Tune grouping and review routing on validation."""

import argparse
import hashlib
import json
import statistics
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from docvision.data.cord import fingerprint, parse_ground_truth
from docvision.data.schema import LINE_ITEM_FIELDS
from docvision.models.relation_head import RelationHead, weights_id
from docvision.postprocess.decode import assemble, decode
from docvision.postprocess.grouping import candidates, group_items
from docvision.validation.confidence import ece, scores, select_review_cutoff
from docvision.validation.rules import validate


def gold_groups(spans, group_ids):
    groups = {}
    for s in spans:
        ids = {group_ids[i] for i in s.field.token_indices}
        if (
            s.kind in LINE_ITEM_FIELDS
            and len(ids) == 1
            and -1 not in ids
            and None not in ids
        ):
            groups.setdefault(next(iter(ids)), []).append(s)
    return list(groups.values())


def links(groups):
    return {
        frozenset((a.key, b.key))
        for row in groups
        for a, b in combinations(row, 2)
        if a.kind != b.kind
    }


def read_split(root, split, tagger, manifest):
    from datasets import load_from_disk

    from docvision.models.rule_baseline import predict

    if split not in ("train", "validation"):
        raise ValueError("Use train or validation")
    ds = load_from_disk(str(Path(root) / split))
    expected = manifest["splits"][split]
    if len(expected) != len(ds):
        raise ValueError("Split size differs from frozen manifest")
    docs = []
    for i, row in enumerate(ds):
        sample_id = f"cord-{split}-{i:04d}"
        raw = row["ground_truth"]
        if expected[i] != sample_id or manifest["fingerprints"][
            sample_id
        ] != fingerprint(raw):
            raise ValueError(f"Manifest mismatch at {sample_id}")
        img = row["image"]
        data = parse_ground_truth(json.loads(raw), *img.size)
        words, boxes, labels = data["words"], data["boxes"], data["labels"]
        pred = tagger.predict(words, boxes, img, return_hidden=True)
        gold = decode(words, boxes, labels, [1.0] * len(words))
        rule = predict(words, boxes)
        docs.append(
            {
                "gold": gold,
                "groups": gold_groups(gold, data["group_ids"]),
                "hidden": pred["hidden"],
                "pred": decode(words, boxes, pred["labels"], pred["probs"]),
                "b0": decode(words, boxes, rule["labels"], rule["probs"]),
            }
        )
    return docs


def train_epoch(head, docs, cfg, rng):
    for k in rng.permutation(len(docs)):
        doc = docs[k]
        spans = sorted(
            (s for row in doc["groups"] for s in row),
            key=lambda s: s.field.token_indices[0],
        )
        gold = links(doc["groups"])
        positive, negative = [], []
        for i, j in candidates(spans):
            pair = frozenset((spans[i].key, spans[j].key))
            (positive if pair in gold else negative).append((i, j))
        n = min(len(negative), cfg["negative_ratio"] * max(1, len(positive)))
        pairs = positive + [
            negative[i] for i in rng.choice(len(negative), n, replace=False)
        ]
        if pairs:
            y = np.arange(len(pairs)) < len(positive)
            head.step(
                head.features(spans, doc["hidden"], pairs), y, cfg["learning_rate"]
            )


def counts(actual, predicted):
    return np.array(
        [len(actual & predicted), len(predicted - actual), len(actual - predicted)]
    )


def evaluate(
    docs, head=None, source="pred", taus=(0.8,), row_threshold=0.3, receipt_counts=None
):
    link_counts = np.zeros(3, dtype=int)
    field_counts = np.zeros(3, dtype=int)
    flag_counts = {t: np.zeros(3, dtype=int) for t in taus}
    observations = []
    for doc in docs:
        spans = doc[source]
        items = [s for s in spans if s.kind in LINE_ITEM_FIELDS]
        groups = group_items(items, doc["hidden"], head, row_threshold)
        structured = assemble(spans, groups)
        emitted = [
            s
            for s in spans
            if s.kind in LINE_ITEM_FIELDS
            or getattr(structured, s.kind.lower()) is s.field
        ]
        gold_keys = {s.key for s in doc["gold"]}
        field_errors = counts(gold_keys, {s.key for s in emitted})
        relation_errors = counts(links(doc["groups"]), links(groups))
        field_counts += field_errors
        link_counts += relation_errors
        wrong = bool(sum(field_errors[1:]) + sum(relation_errors[1:]))
        observations.extend((s.field.confidence, s.key in gold_keys) for s in emitted)
        document = structured.to_dict()
        for tau in taus:
            flagged = validate(document, tau)["needs_review"]
            if receipt_counts is not None and len(taus) == 1:
                receipt_counts.append(
                    [
                        *relation_errors.tolist(),
                        int(flagged and wrong),
                        int(flagged and not wrong),
                        int(wrong and not flagged),
                    ]
                )
            flag_counts[tau] += [
                flagged and wrong,
                flagged and not wrong,
                wrong and not flagged,
            ]
    by_tau = {t: scores(*c.tolist()) for t, c in flag_counts.items()}
    best = select_review_cutoff(by_tau)
    return {
        "documents": len(docs),
        "relation": scores(*link_counts.tolist()),
        "field": scores(*field_counts.tolist()),
        "field_ece": ece(observations),
        "review_tau": best,
        "flags": by_tau[best],
        "review_sweep": by_tau,
    }


def bootstrap_intervals(docs, row, head=None):
    """Receipt bootstrap at fixed settings; thresholds are not refit in resamples."""
    receipts = []
    evaluate(
        docs,
        head,
        taus=[row["review_tau"]],
        row_threshold=row["link_threshold"],
        receipt_counts=receipts,
    )
    rng = np.random.default_rng(2024)
    sampled = rng.integers(len(receipts), size=(2000, len(receipts)))
    tp, fp, fn, alarms, false_alarms, missed = (
        np.asarray(receipts)[sampled].sum(axis=1).T
    )

    def interval(num, den):
        valid = den > 0
        return (
            np.quantile(num[valid] / den[valid], [0.025, 0.975]).tolist()
            if valid.any()
            else None
        )

    return {
        "relation_f1": interval(2 * tp, 2 * tp + fp + fn),
        "flag_precision": interval(alarms, alarms + false_alarms),
        "flag_recall": interval(alarms, alarms + missed),
    }


def run(train, val, cfg, out, tagger=""):
    out.mkdir(exist_ok=True, parents=True)
    taus = cfg["review_thresholds"]
    grid = cfg["link_thresholds"]
    row_sweep = {t: evaluate(val, row_threshold=t)["relation"]["f1"] for t in grid}
    row_threshold = max(grid, key=lambda t: row_sweep[t] or 0)
    base = evaluate(val, taus=taus, row_threshold=row_threshold)
    base.update(link_threshold=row_threshold, link_sweep=row_sweep)
    base["bootstrap_95"] = bootstrap_intervals(val, base)
    result = {
        "split": "validation",
        "heuristic": base,
        "b0": evaluate(val, source="b0", taus=taus),
        "seeds": {},
    }
    result["b0"]["confidence_note"] = (
        "Every emitted B0 field has confidence 0.55. Flag and calibration metrics are not comparable."
    )
    for seed in cfg["seeds"]:
        folder = out / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        state = folder / "latest.npz"
        best_path = folder / "head.npz"
        head = RelationHead(train[0]["hidden"].shape[1], seed)
        sweep = np.full(len(grid), -1.0)
        start, best = 0, -1
        if state.exists():
            with np.load(state) as data:
                head.weights, head.bias = data["weights"], float(data["bias"])
                start, best = int(data["epoch"]), float(data["best"])
                sweep = data["sweep"]
        for epoch in range(start, cfg["epochs"]):
            train_epoch(head, train, cfg, np.random.default_rng([seed, epoch]))
            for idx, threshold in enumerate(grid):
                head.threshold = threshold
                f1 = evaluate(val, head)["relation"]["f1"] or 0
                sweep[idx] = max(sweep[idx], f1)
                if f1 > best:
                    best = f1
                    head.save(best_path)
            tmp = folder / "state.tmp.npz"
            np.savez(
                tmp,
                weights=head.weights,
                bias=head.bias,
                epoch=epoch + 1,
                best=best,
                sweep=sweep,
            )
            tmp.replace(state)
        chosen = RelationHead.load(best_path)
        if chosen.tagger != tagger:
            chosen.tagger = tagger
            chosen.save(best_path)
        result["seeds"][seed] = dict(
            link_threshold=chosen.threshold, **evaluate(val, chosen, taus=taus)
        )
        row = result["seeds"][seed]
        row["link_sweep"] = dict(zip(grid, sweep.tolist(), strict=True))
        row["bootstrap_95"] = bootstrap_intervals(val, row, chosen)
    fs = [row["relation"]["f1"] for row in result["seeds"].values()]
    result["relation_f1_mean"] = (
        statistics.mean(fs) if all(v is not None for v in fs) else None
    )
    result["relation_f1_sample_sd"] = (
        statistics.stdev(fs) if len(fs) > 1 and None not in fs else None
    )
    (out / "validation.json").write_text(json.dumps(result, indent=2))
    write_table(result, out)
    return result


def write_table(result, out):
    def pct(number):
        return "n/a" if number is None else f"{100 * number:.1f}%"

    rows = [("B0 rules", result["b0"]), ("Tagger + row grouping", result["heuristic"])]
    rows.extend(
        (f"Tagger + learned links (seed {seed})", row)
        for seed, row in result["seeds"].items()
    )
    lines = [
        "# CORD validation",
        "",
        "| Method | Relation F1 | Flag precision | Flag recall | Field ECE | Review cutoff |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in rows:
        values = [
            pct(row["relation"]["f1"]),
            pct(row["flags"]["precision"]),
            pct(row["flags"]["recall"]),
            pct(row["field_ece"]),
            str(row["review_tau"]),
        ]
        if label == "B0 rules":
            values[1:] = ["n/a"] * 4
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines.extend(
        [
            "",
            f"Learned relation F1 mean: {pct(result['relation_f1_mean'])}.",
            f"Sample standard deviation: {pct(result['relation_f1_sample_sd'])} (percentage-point scale).",
            "",
            "B0 assigns a fixed confidence to every emitted field. See the raw counts for its all-review operating point.",
            "All settings selected on validation. Raw counts are in validation.json.",
        ]
    )
    (out / "validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_identity(tagger_dir, config, manifest):
    """Fingerprint the frozen inference assets and split membership across machines."""
    assets = {}
    for path in sorted(tagger_dir.iterdir()):
        if path.suffix in {".json", ".yaml", ".safetensors", ".model"}:
            with path.open("rb") as stream:
                assets[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not any(name.endswith(".safetensors") for name in assets):
        raise ValueError("Missing frozen tagger weights")
    split_bytes = json.dumps(manifest, sort_keys=True).encode()
    return {
        "protocol": 2,
        "config": config,
        "assets_sha256": assets,
        "manifest_sha256": hashlib.sha256(split_bytes).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tagger", required=True, help="Frozen CORD tagger directory")
    p.add_argument("--data", default="data/raw/cord-v2")
    p.add_argument("--config", default="configs/relation.yaml")
    p.add_argument("--output", default="runs/u3-relation")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--mlflow",
        action="store_true",
        help="Log each seed to the configured MLflow store",
    )
    args = p.parse_args()
    from docvision.models.layoutlmv3_tagger import load_tagger

    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = json.loads(Path("data/splits/cord_split_v1.json").read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    provenance = run_identity(Path(args.tagger), cfg, manifest)
    meta = out / "run.json"
    if meta.exists() and json.loads(meta.read_text()) != provenance:
        p.error("Settings or checkpoint changed. Choose a fresh output directory.")
    meta.write_text(json.dumps(provenance, indent=2))
    tagger = load_tagger(args.tagger, device=args.device)
    train, val = (
        read_split(args.data, split, tagger, manifest)
        for split in ("train", "validation")
    )
    result = run(train, val, cfg, out, weights_id(args.tagger))
    if args.mlflow:
        import mlflow

        mlflow.set_experiment("docvision-u3-relation")
        for seed, row in result["seeds"].items():
            with mlflow.start_run(run_name=f"relation-s{seed}") as active:
                mlflow.log_params(
                    {
                        "seed": seed,
                        "tagger_weights_sha256": provenance["assets_sha256"][
                            "model.safetensors"
                        ],
                        "split": "validation",
                        "link_threshold": row["link_threshold"],
                        "review_tau": row["review_tau"],
                    }
                )
                for family in ("relation", "field", "flags"):
                    mlflow.log_metrics(
                        {
                            f"{family}_{k}": v
                            for k, v in row[family].items()
                            if v is not None
                        }
                    )
                if row["field_ece"] is not None:
                    mlflow.log_metric("field_ece", row["field_ece"])
                mlflow.log_artifact(str(out / f"seed-{seed}" / "head.npz"))
                row["run_id"] = active.info.run_id
        (out / "validation.json").write_text(json.dumps(result, indent=2))
    print(
        f"Validation relation F1 (mean): {result['relation_f1_mean']}. Full counts: {out / 'validation.json'}"
    )


if __name__ == "__main__":
    main()
