"""Score CORD checkpoints against the tracked split manifest.

From the project root, run PYTHONPATH=src python -m docvision.evaluation.evaluate
for B0 validation. Add --models B0 B1 B2 M1 M2 to include trained checkpoints.
A relation plan is a JSON array of rows with model (M1 or M2), tagger_seed,
head_seed, head (path relative to the plan), sha256 (head file), and review_tau
(selected on validation). Pair each head with its original training tagger.

Rehearse the complete suite on validation with the frozen weights. For the
single team-wide official run, use that suite and the agreed frozen Git commit.
The local restart guard covers worktrees sharing a Git directory. Coordinate
across independent clones. An interrupted test leaves its reservation in place.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from docvision.data.cord import fingerprint, parse_ground_truth
from docvision.data.schema import LABELS
from docvision.evaluation.metrics import field_scores

ROOT = Path(__file__).resolve().parents[3]
FAMILIES = {"B2": "text_baseline", "M1": "layoutlmv3", "M2": "lilt"}
MODELS = ("B0", "B1", *FAMILIES)
SEEDS = (13, 42, 2024)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def load_receipts(root, split, images):
    from datasets import load_from_disk

    manifest = json.loads((ROOT / "data/splits/cord_split_v1.json").read_text())
    ids = manifest["splits"][split]
    rows = load_from_disk(str(root / split))
    if not images:
        rows = rows.select_columns(["ground_truth"])
    docs = []
    for index, (key, row) in enumerate(zip(ids, rows, strict=True)):
        raw = row["ground_truth"]
        if (
            key != f"cord-{split}-{index:04d}"
            or fingerprint(raw) != manifest["fingerprints"][key]
        ):
            raise ValueError(f"Frozen manifest mismatch at {key}")
        gt = json.loads(raw)
        size = gt["meta"]["image_size"]
        doc = parse_ground_truth(gt, size["width"], size["height"])
        doc["image"] = row["image"].convert("RGB") if images else None
        docs.append(doc)
    if not docs:
        raise ValueError("Empty split")
    return docs


def checkpoint_digest(path):
    if path.is_file():
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    checksum = hashlib.sha256()
    for file in sorted(f for f in path.rglob("*") if f.is_file()):
        with file.open("rb") as stream:
            checksum.update(file.relative_to(path).as_posix().encode() + b"\0")
            checksum.update(hashlib.file_digest(stream, "sha256").digest())
    return checksum.hexdigest()


def scorer(model, path, seed, device):
    if model == "B0":
        from docvision.models.rule_baseline import predict

        return predict
    if model == "B1":
        import torch

        from docvision.models.baseline_crf import BiLSTMCRF, encode

        state = torch.load(path, map_location=device, weights_only=True)
        cfg = state["config"]
        if cfg["seed"] != seed or state["labels"] != LABELS:
            raise ValueError(f"B1 checkpoint seed or labels mismatch at {path}")
        net = BiLSTMCRF(
            len(state["vocab"]) + 2, cfg["embedding_dim"], cfg["hidden_size"]
        ).to(device)
        net.load_state_dict(state["model"])
        net.eval()

        def predict(words, boxes, image):
            ids = encode(words, state["vocab"]).unsqueeze(0).to(device)
            return {"labels": [LABELS[i] for i in net.decode(ids)[0]] if words else []}

        return predict

    from docvision.models.layoutlmv3_tagger import load_tagger

    tagger = load_tagger(path, device=device)
    if (
        tagger.config["model"]["name"] != FAMILIES[model]
        or tagger.config["seed"] != seed
        or list(tagger.id2label.values()) != LABELS
    ):
        raise ValueError(f"Unexpected family, seed or label map at {path}")
    return tagger.predict


def score_run(docs, predict, heads):
    predictions, structured = [], []
    for doc in docs:
        words, boxes = doc["words"], doc["boxes"]
        # Use the public inference API. Gold labels and groups are scoring inputs only.
        result = predict(
            words, boxes, doc["image"], **({"return_hidden": True} if heads else {})
        )
        predictions.append(result["labels"])
        if heads:
            from docvision.postprocess.decode import decode
            from docvision.training.train_relation import gold_groups

            gold = decode(words, boxes, doc["labels"], [1.0] * len(words))
            structured.append(
                {
                    "gold": gold,
                    "groups": gold_groups(gold, doc["group_ids"]),
                    "hidden": result["hidden"],
                    "pred": decode(words, boxes, result["labels"], result["probs"]),
                }
            )
    scores = field_scores([doc["labels"] for doc in docs], predictions)
    if heads:
        from docvision.training.train_relation import evaluate

        scores["structure"] = [
            {
                "head_seed": row["head_seed"],
                "head_sha256": row["digest"],
                "review_tau": row["review_tau"],
                "scores": evaluate(structured, head=head, taus=(row["review_tau"],)),
            }
            for row, head in heads
        ]
    return scores


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--models", choices=MODELS, nargs="+", default=["B0"])
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    p.add_argument("--data-root", type=Path, default=ROOT / "data/raw/cord-v2")
    p.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    p.add_argument(
        "--relation-plan",
        type=Path,
        help="JSON rows pairing heads with frozen taggers and review cutoffs",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--frozen-commit", help="Full Git SHA agreed by the team")
    args = p.parse_args(argv)
    test = args.split == "test"
    if test and (not args.allow_test or not args.frozen_commit):
        p.error("Test requires --allow-test and --frozen-commit")
    if test and (
        set(args.models) != set(MODELS)
        or set(args.seeds) != set(SEEDS)
        or not args.relation_plan
    ):
        p.error(
            "Official test requires all five models, all three seeds and the frozen relation plan"
        )
    if not test and (args.allow_test or args.frozen_commit):
        p.error("Test authorization flags apply only to --split test")
    commit = git("rev-parse", "HEAD")
    if test and (
        commit != args.frozen_commit
        or git("status", "--porcelain", "--", "src", "configs", "data/splits")
    ):
        p.error(
            "Expected the exact frozen commit and clean source, configs and manifests"
        )
    output = (
        ROOT / "runs" / ("test_final.json" if test else "evaluation_validation.json")
    )
    jobs = {}
    for model in dict.fromkeys(args.models):
        for seed in [None] if model == "B0" else dict.fromkeys(args.seeds):
            path = None
            if model == "B1":
                path = args.checkpoints / f"b1_seed{seed}/best.pt"
            elif model in FAMILIES:
                path = args.checkpoints / f"{FAMILIES[model]}_seed{seed}/best"
            if path is not None and not path.exists():
                raise FileNotFoundError(path)
            jobs[model, seed] = (path, [])
    if args.relation_plan:
        from docvision.models.relation_head import load_head

        rows = json.loads(args.relation_plan.read_text())
        if test and (not rows or sorted(r["head_seed"] for r in rows) != sorted(SEEDS)):
            p.error("Expected the three frozen relation heads")
        if test:
            rel = args.relation_plan.resolve().relative_to(ROOT.resolve())
            if git("show", f"HEAD:{rel.as_posix()}") != args.relation_plan.read_text().strip():
                p.error("Relation plan must match its committed contents")
        for row in rows:
            path = args.relation_plan.parent / row["head"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if (
                row["model"] not in ("M1", "M2")
                or digest != row["sha256"]
                or not 0 <= row["review_tau"] <= 1
            ):
                p.error("Invalid relation model, head checksum or validation cutoff")
            jobs[row["model"], row["tagger_seed"]][1].append(
                (dict(row, digest=digest), load_head(path))
            )
    suite = [
        {
            "model": model,
            "seed": seed,
            "checkpoint_sha256": checkpoint_digest(path) if path else None,
            "heads": [
                {k: row[k] for k in ("head_seed", "digest", "review_tau")}
                for row, _ in heads
            ],
        }
        for (model, seed), (path, heads) in jobs.items()
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    if test:
        if output.exists():
            p.error("Official result already exists")
        # Exclusive across worktrees sharing this clone; keep evidence even after failure.
        common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir"))
        with (common / "docvision-official-test.started").open("x") as marker:
            marker.write(commit + "\n")
    docs = load_receipts(args.data_root, args.split, "M1" in args.models)
    report = {
        "split": args.split,
        "commit": commit,
        "receipts": len(docs),
        "suite": suite,
        "runs": [],
    }
    for (model, seed), (path, heads) in jobs.items():
        predict = scorer(model, path, seed, args.device)
        result = score_run(docs, predict, heads)
        report["runs"].append({"model": model, "seed": seed, "scores": result})
        del predict
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(output)
    print(output)


if __name__ == "__main__":
    main()
