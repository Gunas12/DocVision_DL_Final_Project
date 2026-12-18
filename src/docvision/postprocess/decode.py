"""Recover typed spans and keep the original OCR evidence."""

import math
import re
from dataclasses import dataclass

from docvision.data.schema import (
    FIELDS,
    LINE_ITEM_FIELDS,
    Document,
    ExtractedField,
    LineItem,
)


def parse_amount(text):
    """CORD convention: a single separator before three digits groups thousands."""
    s = re.sub(r"^(?:rp\.?|idr|usd|\$)\s*", "", text.strip(), flags=re.IGNORECASE)
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    if not re.fullmatch(
        r"[+-]?(?:\d+|\d{1,3}(?:([., ])\d{3})(?:\1\d{3})*)(?:[.,]\d{1,2})?", s
    ):
        return None
    decimal = re.search(r"[.,](\d{1,2})$", s)
    whole = s[: decimal.start()] if decimal else s
    if decimal and decimal.group()[0] in whole:
        return None
    value = float(re.sub(r"[., ]", "", whole) + ("." + decimal[1] if decimal else ""))
    return value if math.isfinite(value) else None


def parse_quantity(text):
    """Read a count with an optional multiplier sign: ``2``, ``2x``, ``x2``, ``2 X``."""
    s = re.sub(r"^[x\u00d7]\s*|\s*[x\u00d7]$", "", text.strip(), flags=re.IGNORECASE)
    return parse_amount(s)


def _parse_value(kind, text):
    if kind == "ITEM_NAME":
        return None
    if kind == "QTY":
        return parse_quantity(text)
    if kind == "UNIT_PRICE":
        text = re.sub(r"^[@x\u00d7]\s*", "", text.strip(), flags=re.IGNORECASE)
    return parse_amount(text)


@dataclass
class Span:
    kind: str
    field: ExtractedField

    @property
    def key(self):
        return self.kind, tuple(self.field.token_indices)


def decode(words, boxes, labels, probs):
    if len({len(words), len(boxes), len(labels), len(probs)}) != 1:
        raise ValueError("Expected one box, BIO label and probability per word")
    chunks = []
    for i, label in enumerate(labels):
        if not 0 <= probs[i] <= 1:
            raise ValueError("Probability outside [0,1]")
        if label == "O":
            continue
        prefix, _, kind = label.partition("-")
        if prefix not in ("B", "I") or kind not in FIELDS:
            raise ValueError(f"Unknown BIO tag {label}")
        if (
            prefix == "I"
            and chunks
            and chunks[-1][0] == kind
            and chunks[-1][1][-1] == i - 1
        ):
            chunks[-1][1].append(i)
        else:
            chunks.append((kind, [i]))
    spans = []
    for kind, ids in chunks:
        text = " ".join(words[i] for i in ids)
        box = [
            op(boxes[i][k] for i in ids) for k, op in enumerate((min, min, max, max))
        ]
        value = _parse_value(kind, text)
        spans.append(
            Span(
                kind, ExtractedField(text, value, min(probs[i] for i in ids), box, ids)
            )
        )
    return spans


def assemble(spans, groups):
    document = Document()
    for group in groups:
        item = LineItem()
        for span in group:
            attr = "name" if span.kind == "ITEM_NAME" else span.kind.lower()
            setattr(item, attr, span.field)
        document.menu.append(item)
    for span in spans:
        if span.kind not in LINE_ITEM_FIELDS:
            attr = span.kind.lower()
            previous = getattr(document, attr)
            if previous is None or span.field.confidence > previous.confidence:
                setattr(document, attr, span.field)
    return document


def conflicting_totals(words, boxes, labels, probs):
    """Document fields tagged more than once with different values: {"TOTAL": ["9.00", "8.00"]}.

    A document keeps one value per field, so the reviewer must learn about the others.
    """
    found = {}
    for span in decode(words, boxes, labels, probs):
        if span.kind not in LINE_ITEM_FIELDS:
            text, value = span.field.text, span.field.value
            found.setdefault(span.kind, {}).setdefault(
                text if value is None else value, text
            )
    return {
        kind: list(values.values()) for kind, values in found.items() if len(values) > 1
    }


def structure(words, boxes, labels, probs, prediction=None):
    from docvision.postprocess.grouping import group_items

    spans = decode(words, boxes, labels, probs)
    items = [s for s in spans if s.kind in LINE_ITEM_FIELDS]
    prediction = prediction or {}
    groups = group_items(
        items,
        prediction.get("hidden"),
        prediction.get("relation_head"),
        prediction.get("row_threshold", 0.3),
    )
    return assemble(spans, groups)
