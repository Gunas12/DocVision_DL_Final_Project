"""Train on official train only. Tune grouping and review routing on validation."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from docvision.data.cord import fingerprint, parse_ground_truth
from docvision.data.schema import LINE_ITEM_FIELDS
from docvision.postprocess.decode import decode
from docvision.postprocess.grouping import candidates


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
