"""Measure differing editable cells per adjudicated receipt.

Each JSONL row contains image_hash, prediction and correction (the complete
reviewed reference). Include an unchanged pair for each verified correct
receipt. The caller supplies one final pair per receipt per model. An
auto-approval alone is insufficient evidence that the prediction is correct.
Menu cells are identified by displayed row and column, so row order matters.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from docvision.validation.confidence import scores

TOTAL_FIELDS = ("subtotal", "tax", "service", "discount", "total")
ITEM_FIELDS = ("name", "qty", "unit_price", "price")


def _text(value):
    if isinstance(value, dict):
        value = value["text"]
    return "" if value is None else str(value)


def _cells(document):
    if not isinstance(document, dict) or not ({"menu", *TOTAL_FIELDS} & document.keys()):
        raise ValueError("Expected a structured receipt with editable fields")
    cells = {key: _text(document.get(key)) for key in TOTAL_FIELDS}
    for index, item in enumerate(document.get("menu", [])):
        for key in ITEM_FIELDS:
            cells[f"menu[{index}].{key}"] = _text(item.get(key))
    return {key: value for key, value in cells.items() if value}


def _index(records):
    result = {}
    for record in records:
        key = record["image_hash"]
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError("Supply one final reviewed pair per unique, nonempty image_hash")
        prediction = record["prediction"]
        original = prediction.get("document", prediction)
        correction = record["correction"]
        reviewed = correction.get("document", correction)
        flag = prediction.get("needs_review", original.get("needs_review"))
        result[key] = (_cells(original), _cells(reviewed), flag)
    return result


def _summarize(index):
    total_edits = changed_docs = flagged_correctly = false_alarms = missed = routed = 0
    fields = Counter()
    for predicted, reference, flag in index.values():
        changed = [key for key in predicted.keys() | reference.keys() if predicted.get(key) != reference.get(key)]
        for key in changed:
            fields[key.rsplit(".", 1)[-1]] += 1
        total_edits += len(changed)
        changed_docs += bool(changed)
        if flag is not None:
            if not isinstance(flag, bool):
                raise ValueError("needs_review must be a boolean")
            routed += 1
            flagged_correctly += flag and bool(changed)
            false_alarms += flag and not changed
            missed += not flag and bool(changed)
    return {
        "reviewed_receipts": len(index),
        "receipts_with_edits": changed_docs,
        "field_edits": total_edits,
        "field_edits_per_receipt": total_edits / len(index) if index else None,
        "edits_by_field": dict(sorted(fields.items())),
        "receipts_with_routing_decision": routed,
        "routing_against_field_edits": scores(flagged_correctly, false_alarms, missed),
    }


def review_effort(records):
    return _summarize(_index(records))


def compare_review_effort(before, after):
    first, second = _index(before), _index(after)
    if first.keys() != second.keys() or any(first[k][1] != second[k][1] for k in first):
        raise ValueError("Comparison requires identical receipt IDs and reviewed reference cells")
    baseline, candidate = _summarize(first), _summarize(second)
    return {
        "before": baseline, "after": candidate,
        "fewer_edits_per_receipt": (
            (baseline["field_edits"] - candidate["field_edits"]) / len(first) if first else None
        ),
    }


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_jsonl", type=Path)
    parser.add_argument("--compare", type=Path, help="Candidate predictions with the same adjudicated references")
    args = parser.parse_args()
    rows = _rows(args.reviewed_jsonl)
    summary = compare_review_effort(rows, _rows(args.compare)) if args.compare else review_effort(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
