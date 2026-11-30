"""OCR-to-JSON inference pipeline with optional model and structure adapters."""

from __future__ import annotations

import importlib
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from docvision.data.schema import (
    DOCUMENT_FIELDS,
    LINE_ITEM_FIELDS,
    Document,
    ExtractedField,
    LineItem,
    ReviewFlag,
)
from docvision.ocr.engine import ImageSource, OCREngine, load_image

_DEFAULT_OCR = OCREngine(os.environ.get("DOCVISION_OCR_BACKEND", "auto"))
_LOADED_TAGGER: Any = None
_LOADED_TAGGER_PATH: str | None = None


def _find_callable(
    modules: Sequence[str], name: str
) -> Callable[..., Any] | None:
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name:
                continue
            raise
        candidate = getattr(module, name, None)
        if callable(candidate):
            return candidate
    return None


def _configured_predictor() -> Callable[..., Any] | None:
    global _LOADED_TAGGER, _LOADED_TAGGER_PATH
    model_dir = os.environ.get("DOCVISION_MODEL_DIR")
    if model_dir:
        if _LOADED_TAGGER is None or _LOADED_TAGGER_PATH != model_dir:
            module = importlib.import_module("docvision.models.layoutlmv3_tagger")
            _LOADED_TAGGER = module.load_tagger(model_dir, device="cpu")
            _LOADED_TAGGER_PATH = model_dir
        return _LOADED_TAGGER.predict
    return _find_callable(("docvision.models",), "predict")


def _line_groups(
    words: list[str], boxes: list[list[int]]
) -> list[list[int]]:
    rows: dict[int, list[int]] = {}
    for index, box in enumerate(boxes):
        center = (box[1] + box[3]) // 2
        row_key = next(
            (key for key in rows if abs(key - center) <= 15),
            center,
        )
        rows.setdefault(row_key, []).append(index)
    return [
        sorted(indices, key=lambda index: boxes[index][0])
        for _, indices in sorted(rows.items())
    ]


_AMOUNT_PATTERN = re.compile(r"^\(?-?\$?\d[\d,]*(?:\.\d{1,2})?\)?$")


def _is_amount(text: str) -> bool:
    return bool(_AMOUNT_PATTERN.fullmatch(text.strip().replace(" ", "")))


def _fallback_prediction(words: list[str], boxes: list[list[int]]) -> dict[str, Any]:
    labels = ["O"] * len(words)
    confidences = [0.0] * len(words)
    for indices in _line_groups(words, boxes):
        line = " ".join(words[index].casefold() for index in indices)
        if not any(_is_amount(words[index]) for index in indices):
            continue
        document_field = next(
            (
                field
                for keyword, field in (
                    ("subtotal", "SUBTOTAL"),
                    ("sub total", "SUBTOTAL"),
                    ("tax", "TAX"),
                    ("service", "SERVICE"),
                    ("discount", "DISCOUNT"),
                    ("total", "TOTAL"),
                )
                if keyword in line
            ),
            None,
        )
        amount_indices = [index for index in indices if _is_amount(words[index])]
        value_index = amount_indices[-1]
        if document_field:
            labels[value_index] = f"B-{document_field}"
            confidences[value_index] = 0.55
            continue
        name_indices = [
            index
            for index in indices
            if not _is_amount(words[index])
            and any(character.isalpha() for character in words[index])
        ]
        if name_indices:
            labels[name_indices[0]] = "B-ITEM_NAME"
            confidences[name_indices[0]] = 0.55
            labels[value_index] = "B-PRICE"
            confidences[value_index] = 0.55
    return {"labels": labels, "probs": confidences}


def _prediction(
    words: list[str],
    boxes: list[list[int]],
    image: Any,
    predictor: Callable[..., Any] | None,
) -> dict[str, Any]:
    predictor = predictor or _configured_predictor()
    if predictor is None:
        return _fallback_prediction(words, boxes)
    result = predictor(words=words, boxes=boxes, image=image)
    if isinstance(result, dict):
        labels = result.get("labels")
        confidences = result.get("probs", result.get("confidences"))
    else:
        raise TypeError("The token predictor must return a mapping.")
    if not isinstance(labels, list) or len(labels) != len(words):
        raise ValueError("The token predictor must return one label per OCR word.")
    if not isinstance(confidences, (list, tuple)) or len(confidences) != len(words):
        raise ValueError("The token predictor must return one confidence per OCR word.")
    return {"labels": labels, "probs": [float(value) for value in confidences]}


def _span_field(
    indices: list[int],
    words: list[str],
    boxes: list[list[int]],
    confidences: list[float],
) -> ExtractedField:
    selected_boxes = [boxes[index] for index in indices]
    return ExtractedField(
        text=" ".join(words[index] for index in indices),
        value=_parse_number(" ".join(words[index] for index in indices)),
        confidence=sum(confidences[index] for index in indices) / len(indices),
        box=[
            min(box[0] for box in selected_boxes),
            min(box[1] for box in selected_boxes),
            max(box[2] for box in selected_boxes),
            max(box[3] for box in selected_boxes),
        ],
        token_indices=indices,
    )


def _parse_number(text: str) -> float | None:
    cleaned = text.strip().replace(",", "").replace("$", "").replace(" ", "")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = f"-{cleaned[1:-1]}"
    try:
        return float(cleaned)
    except ValueError:
        return None


def _fallback_structure(
    words: list[str],
    boxes: list[list[int]],
    labels: list[str],
    confidences: list[float],
) -> Document:
    spans: list[tuple[str, list[int]]] = []
    current_field: str | None = None
    current_indices: list[int] = []
    for index, raw_label in enumerate(labels):
        prefix, separator, field_name = raw_label.partition("-")
        if not separator or field_name not in (*LINE_ITEM_FIELDS, *DOCUMENT_FIELDS):
            prefix, field_name = "O", ""
        if prefix == "I" and field_name == current_field:
            current_indices.append(index)
            continue
        if current_field and current_indices:
            spans.append((current_field, current_indices))
        current_field = field_name if prefix in ("B", "I") else None
        current_indices = [index] if current_field else []
    if current_field and current_indices:
        spans.append((current_field, current_indices))

    document = Document()
    current_item: LineItem | None = None
    field_attributes = {
        "ITEM_NAME": "name",
        "QTY": "qty",
        "UNIT_PRICE": "unit_price",
        "PRICE": "price",
    }
    for field_name, indices in spans:
        value = _span_field(indices, words, boxes, confidences)
        if field_name in field_attributes:
            if field_name == "ITEM_NAME" or current_item is None:
                current_item = LineItem()
                document.menu.append(current_item)
            setattr(current_item, field_attributes[field_name], value)
        else:
            setattr(document, field_name.casefold(), value)
    return document


def _document_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Document):
        return value.to_dict()
    if isinstance(value, dict):
        return value
    if callable(getattr(value, "to_dict", None)):
        return value.to_dict()
    raise TypeError("The structure adapter must return a Document or mapping.")


def _add_fallback_validation(document: dict[str, Any]) -> None:
    flags = document.setdefault("review_flags", [])
    for field_name in ("subtotal", "tax", "service", "discount", "total"):
        field_value = document.get(field_name)
        if field_value and field_value.get("confidence", 0.0) < 0.75:
            flags.append(
                ReviewFlag(
                    kind="low_confidence",
                    field=field_name.upper(),
                    message="The extracted value has low confidence.",
                ).__dict__
            )
    if not document.get("total"):
        flags.append(
            ReviewFlag(
                kind="missing_field",
                field="TOTAL",
                message="A document total was not detected.",
            ).__dict__
        )
    document["needs_review"] = bool(flags)


def get_model_info() -> dict[str, str | None]:
    model_dir = os.environ.get("DOCVISION_MODEL_DIR")
    if model_dir:
        return {"name": Path(model_dir).name, "type": "configured"}
    predictor = _find_callable(("docvision.models",), "predict")
    if predictor:
        return {"name": predictor.__module__, "type": "configured"}
    return {"name": "rule-based fallback", "type": "fallback"}


def infer(
    source: ImageSource,
    *,
    ocr_engine: OCREngine | None = None,
    predictor: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Extract a schema-compatible document and include OCR provenance."""
    image = load_image(source)
    engine = ocr_engine or _DEFAULT_OCR
    words, boxes = engine.extract(image)
    if len(words) != len(boxes):
        raise ValueError("OCR must return one bounding box per word.")
    prediction = _prediction(words, boxes, image, predictor)
    structure = _find_callable(
        (
            "docvision.postprocess",
            "docvision.postprocess.decode",
            "docvision.postprocess.grouping",
            "docvision.validation",
            "docvision.validation.rules",
        ),
        "structure",
    )
    if structure:
        structured = structure(
            words=words,
            boxes=boxes,
            labels=prediction["labels"],
            confidences=prediction["probs"],
        )
        result = _document_dict(structured)
    else:
        result = _fallback_structure(
            words, boxes, prediction["labels"], prediction["probs"]
        ).to_dict()

    validator = _find_callable(
        ("docvision.validation", "docvision.validation.rules"), "validate"
    )
    if validator:
        validated = validator(result)
        if validated is not None:
            result = _document_dict(validated)
    else:
        _add_fallback_validation(result)
    result["ocr"] = {"words": words, "boxes": boxes}
    result["model"] = get_model_info()
    return result
