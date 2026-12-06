"""Word-level BIO inputs, scored as complete entities within each receipt."""
from collections import Counter


def _spans(tags):
    """Strict IOB2: only B starts a field; a matching I continues it."""
    spans = set()
    field = None
    start = 0
    for index, tag in enumerate(tags):
        prefix, _, name = tag.partition("-")
        if tag != "O" and (prefix not in ("B", "I") or not name):
            raise ValueError(f"Invalid BIO tag at token {index}: {tag!r}")
        if field is not None and prefix == "I" and name == field:
            continue
        if field is not None:
            spans.add((field, start, index))
        field = name if prefix == "B" else None
        start = index
    if field is not None:
        spans.add((field, start, len(tags)))
    return spans


def _scores(correct, predicted, gold):
    return {
        "support": gold,
        "predicted": predicted,
        "correct": correct,
        "precision": correct / predicted if predicted else 0.0,
        "recall": correct / gold if gold else 0.0,
        "f1": 2 * correct / (gold + predicted) if gold + predicted else 0.0,
    }


def field_scores(gold, predicted):
    """Micro and per-type entity scores, plus exact BIO sequence match per receipt."""
    gold_counts, pred_counts, hits = Counter(), Counter(), Counter()
    exact = 0
    for index, (expected, actual) in enumerate(zip(gold, predicted, strict=True)):
        if len(expected) != len(actual):
            raise ValueError(f"Receipt {index}: gold and prediction lengths differ")
        expected_spans, actual_spans = _spans(expected), _spans(actual)
        gold_counts.update(field for field, _, _ in expected_spans)
        pred_counts.update(field for field, _, _ in actual_spans)
        hits.update(field for field, _, _ in expected_spans & actual_spans)
        exact += all(a == b for a, b in zip(expected, actual))
    fields = sorted(gold_counts.keys() | pred_counts.keys())
    return {
        "micro": _scores(hits.total(), pred_counts.total(), gold_counts.total()),
        "per_field": {f: _scores(hits[f], pred_counts[f], gold_counts[f]) for f in fields},
        "document_tag_exact_match": exact / len(gold) if len(gold) else 0.0,
    }


def entity_f1(gold, predicted):
    """Scalar validation score consumed by Trainer.evaluate."""
    return field_scores(gold, predicted)["micro"]["f1"]
