"""OCR-to-JSON inference pipeline with optional model and structure adapters."""

from __future__ import annotations

import importlib
import inspect
import logging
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
)
from docvision.ocr.engine import ImageSource, OCREngine, load_image
from docvision.postprocess.decode import conflicting_totals, parse_amount

_LOGGER = logging.getLogger(__name__)
_DEFAULT_OCR = OCREngine(os.environ.get("DOCVISION_OCR_BACKEND", "auto"))
_LOADED_TAGGERS: dict[tuple[str, str], Any] = {}

_MODEL_ALIASES = {
    "layoutlmv3": "layoutlmv3",
    "layoutlmv3-base": "layoutlmv3",
    "lilt": "lilt",
    "xlm-r": "text_baseline",
    "xlmr": "text_baseline",
    "text_baseline": "text_baseline",
}
_MODEL_LABELS = {
    "layoutlmv3": "LayoutLMv3-base",
    "lilt": "LiLT",
    "text_baseline": "XLM-R",
}


def _find_callable(modules: Sequence[str], name: str) -> Callable[..., Any] | None:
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


def _model_family(model_name: str | None) -> str | None:
    if model_name is None:
        return None
    try:
        return _MODEL_ALIASES[model_name.casefold()]
    except KeyError as exc:
        raise ValueError(f"Unsupported model selection: {model_name}") from exc


def _model_dir(family: str | None) -> str | None:
    """Return the configured checkpoint folder of a model family, if it exists."""
    family_path = (
        os.environ.get(f"DOCVISION_MODEL_DIR_{family.upper()}") if family else None
    )
    model_dir = family_path or os.environ.get("DOCVISION_MODEL_DIR")
    if not model_dir and family == "lilt":
        model_dir = "checkpoints/lilt"
    if not model_dir:
        return None
    path = Path(model_dir)
    if not all((path / name).is_file() for name in ("config.yaml", "labels.json", "config.json")):
        return None
    if not any(path.glob("*.safetensors")) and not (path / "pytorch_model.bin").is_file():
        return None
    import yaml

    try:
        config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        if family and config["model"]["name"] != family:
            return None
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        _LOGGER.warning("Invalid checkpoint config at %s", path)
        return None
    return str(path)


def _relation_head_path() -> str | None:
    """Return the configured relation head, if it exists; else rows are used."""
    path = os.environ.get("DOCVISION_RELATION_HEAD")
    if path and not Path(path).is_file():
        _LOGGER.warning("No relation head at %s; grouping by rows.", path)
        return None
    return path


def _configured_predictor(model_name: str | None = None) -> Callable[..., Any] | None:
    family = _model_family(model_name or os.environ.get("DOCVISION_MODEL_NAME"))
    model_dir = _model_dir(family)
    if model_dir:
        cache_key = (family or "configured", model_dir)
        if cache_key not in _LOADED_TAGGERS:
            module = importlib.import_module("docvision.models.layoutlmv3_tagger")
            _LOADED_TAGGERS[cache_key] = module.load_tagger(model_dir, device="cpu")
        tagger = _LOADED_TAGGERS[cache_key]
        loaded_family = tagger.config["model"]["name"]
        if family and loaded_family != family:
            raise ValueError(
                f"Checkpoint at {model_dir!r} is {loaded_family}, not the selected {family} model."
            )
        return tagger.predict
    return _find_callable(("docvision.models",), "predict")


def _line_groups(words: list[str], boxes: list[list[int]]) -> list[list[int]]:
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


def _extraction_warnings(
    words: list[str], boxes: list[list[int]], prediction: dict[str, Any]
) -> list[dict[str, str]]:
    """Reasons to review the page that the extracted fields alone do not show."""
    warnings = []

    def add(kind: str, field_name: str, message: str) -> None:
        warnings.append({"kind": kind, "field": field_name, "message": message})

    labels, probs = prediction["labels"], prediction["probs"]
    if all(label == "O" for label in labels):
        add("empty", "DOCUMENT", "No field was found on this page.")
    if prediction.get("truncated"):
        add(
            "truncated",
            "DOCUMENT",
            "The page is longer than the model input. Its last words were not read.",
        )
    for kind, texts in conflicting_totals(words, boxes, labels, probs).items():
        add("conflict", kind, f"Several different values were found: {', '.join(texts)}.")
    return warnings


def _matching_head(path: str, model_name: str | None) -> bool:
    """A relation head only understands the hidden states of the tagger it was trained on."""
    model_dir = _model_dir(_model_family(model_name or os.environ.get("DOCVISION_MODEL_NAME")))
    if model_dir is None:
        return True  # the caller supplied the tagger itself
    from docvision.models.relation_head import load_head, weights_id

    if load_head(path).tagger == weights_id(model_dir):
        return True
    _LOGGER.warning(
        "Relation head %s was not trained on the tagger in %s; grouping by rows.", path, model_dir
    )
    return False


def _prediction(
    words: list[str],
    boxes: list[list[int]],
    image: Any,
    predictor: Callable[..., Any] | None,
    model_name: str | None,
) -> dict[str, Any]:
    supplied = predictor is not None
    predictor = predictor or _configured_predictor(model_name)
    relation_path = _relation_head_path() if predictor else None
    if relation_path and not supplied and not _matching_head(relation_path, model_name):
        relation_path = None
    if predictor is None:
        from docvision.models.rule_baseline import predict
        predictor = predict
    kwargs = {"words": words, "boxes": boxes, "image": image}
    if relation_path:
        if "return_hidden" not in inspect.signature(predictor).parameters:
            raise ValueError("Configure the trained token tagger paired with the relation head.")
        kwargs["return_hidden"] = True
    result = predictor(**kwargs)
    if isinstance(result, dict):
        labels = result.get("labels")
        confidences = result.get("probs", result.get("confidences"))
    else:
        raise TypeError("The token predictor must return a mapping.")
    if not isinstance(labels, list) or len(labels) != len(words):
        raise ValueError("The token predictor must return one label per OCR word.")
    if not isinstance(confidences, (list, tuple)) or len(confidences) != len(words):
        raise ValueError("The token predictor must return one confidence per OCR word.")
    output = {"labels": labels, "probs": [float(value) for value in confidences]}
    output["truncated"] = bool(result.get("truncated", False))
    if not relation_path and "DOCVISION_ROW_THRESHOLD" in os.environ:
        threshold = float(os.environ["DOCVISION_ROW_THRESHOLD"])
        if not 0 <= threshold <= 1:
            raise ValueError("DOCVISION_ROW_THRESHOLD must be between zero and one")
        output["row_threshold"] = threshold
    if relation_path:
        from docvision.models.relation_head import load_head
        output.update(hidden=result["hidden"], relation_head=load_head(relation_path))
    return output


def _span_field(
    indices: list[int],
    words: list[str],
    boxes: list[list[int]],
    confidences: list[float],
) -> ExtractedField:
    selected_boxes = [boxes[index] for index in indices]
    return ExtractedField(
        text=" ".join(words[index] for index in indices),
        value=parse_amount(" ".join(words[index] for index in indices)),
        confidence=sum(confidences[index] for index in indices) / len(indices),
        box=[
            min(box[0] for box in selected_boxes),
            min(box[1] for box in selected_boxes),
            max(box[2] for box in selected_boxes),
            max(box[3] for box in selected_boxes),
        ],
        token_indices=indices,
    )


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


def _add_fallback_validation(
    document: dict[str, Any],
    confidence_threshold: float,
    validation_options: dict[str, bool],
) -> None:
    flags = document.setdefault("review_flags", [])

    def add_flag(kind: str, field_name: str, message: str) -> None:
        flag = {"kind": kind, "field": field_name, "message": message}
        if flag not in flags:
            flags.append(flag)

    fields = ("subtotal", "tax", "service", "discount", "total")
    if validation_options.get("confidence", True):
        for field_name in fields:
            field_value = document.get(field_name)
            if (
                field_value
                and field_value.get("confidence", 0.0) < confidence_threshold
            ):
                add_flag(
                    "low_confidence",
                    field_name.upper(),
                    "The extracted value has low confidence.",
                )
        for item_index, item in enumerate(document.get("menu", [])):
            for field_name, field_value in item.items():
                if (
                    field_value
                    and field_value.get("confidence", 0.0) < confidence_threshold
                ):
                    add_flag(
                        "low_confidence",
                        f"menu[{item_index}].{field_name}",
                        "The extracted value has low confidence.",
                    )

    if validation_options.get("formats", True):
        for field_name in fields:
            field_value = document.get(field_name)
            if field_value and field_value.get("value") is None:
                add_flag(
                    "format",
                    field_name.upper(),
                    "The extracted amount could not be parsed as a number.",
                )

    if validation_options.get("missing_fields", True) and not document.get("total"):
        add_flag(
            "missing_field",
            "TOTAL",
            "A document total was not detected.",
        )

    if validation_options.get("arithmetic", True):
        subtotal = document.get("subtotal")
        item_sum = sum(
            item.get("price", {}).get("value") or 0
            for item in document.get("menu", [])
            if item.get("price")
        )
        if (
            subtotal
            and document.get("menu")
            and subtotal.get("value") is not None
            and abs(item_sum - subtotal["value"]) > 0.02
        ):
            add_flag(
                "arithmetic",
                "SUBTOTAL",
                "The sum of line-item prices does not match the subtotal.",
            )
        total = document.get("total")
        if (
            total
            and subtotal
            and total.get("value") is not None
            and subtotal.get("value") is not None
        ):
            expected = (
                subtotal["value"]
                + (document.get("tax") or {}).get("value", 0)
                + (document.get("service") or {}).get("value", 0)
                - (document.get("discount") or {}).get("value", 0)
            )
            if abs(expected - total["value"]) > 0.02:
                add_flag(
                    "arithmetic",
                    "TOTAL",
                    "The total does not match subtotal, tax, service, and discount.",
                )

    document["needs_review"] = bool(flags)


def _call_adapter(adapter: Callable[..., Any], context: dict[str, Any]) -> Any:
    try:
        signature = inspect.signature(adapter)
    except (TypeError, ValueError):
        return adapter(**context)
    parameters = signature.parameters
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return adapter(**context)
    positional: list[Any] = []
    keyword: dict[str, Any] = {}
    for name, parameter in parameters.items():
        if name not in context:
            if parameter.default is inspect.Parameter.empty:
                raise TypeError(
                    f"Cannot adapt {adapter.__module__}.{adapter.__name__}: "
                    f"required parameter {name!r} is unsupported."
                )
            continue
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            positional.append(context[name])
        elif parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            keyword[name] = context[name]
    return adapter(*positional, **keyword)


def get_model_info(model_name: str | None = None) -> dict[str, str | None]:
    family = _model_family(model_name or os.environ.get("DOCVISION_MODEL_NAME"))
    model_dir = _model_dir(family)
    if model_dir:
        return {
            "name": _MODEL_LABELS.get(family or "", Path(model_dir).name),
            "type": "configured",
        }
    predictor = _find_callable(("docvision.models",), "predict")
    if predictor:
        return {"name": predictor.__module__, "type": "configured"}
    return {
        "name": _MODEL_LABELS.get(family or "", "rule-based fallback"),
        "type": "fallback",
    }


def infer(
    source: ImageSource,
    *,
    ocr_engine: OCREngine | None = None,
    predictor: Callable[..., Any] | None = None,
    model_name: str | None = None,
    confidence_threshold: float | None = None,
    validation_options: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Extract a schema-compatible document and include OCR provenance."""
    if confidence_threshold is None:
        confidence_threshold = float(os.environ.get("DOCVISION_REVIEW_TAU", "0.8"))
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    if model_name is not None:
        _model_family(model_name)
    options = {
        "arithmetic": True,
        "formats": True,
        "missing_fields": True,
        "confidence": True,
        **(validation_options or {}),
    }
    if any(not isinstance(value, bool) for value in options.values()):
        raise TypeError("Validation options must be boolean values.")
    image = load_image(source)
    engine = ocr_engine or _DEFAULT_OCR
    words, boxes = engine.extract(image)
    if len(words) != len(boxes):
        raise ValueError("OCR must return one bounding box per word.")
    prediction = _prediction(words, boxes, image, predictor, model_name)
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
    structure_context = {
        "words": words,
        "boxes": boxes,
        "labels": prediction["labels"],
        "confidences": prediction["probs"],
        "probs": prediction["probs"],
        "prediction": prediction,
        "image": image,
    }
    if structure:
        structured = _call_adapter(structure, structure_context)
        result = _document_dict(structured)
    else:
        result = _fallback_structure(
            words, boxes, prediction["labels"], prediction["probs"]
        ).to_dict()
    result["extraction_warnings"] = _extraction_warnings(words, boxes, prediction)

    validator = _find_callable(
        ("docvision.validation", "docvision.validation.rules"), "validate"
    )
    if validator:
        validated = _call_adapter(
            validator,
            {
                "document": result,
                "result": result,
                "confidence_threshold": confidence_threshold,
                "threshold": confidence_threshold,
                "validation_options": options,
                "rules": options,
            },
        )
        if validated is not None:
            result = _document_dict(validated)
    else:
        _add_fallback_validation(result, confidence_threshold, options)
    result["ocr"] = {
        "words": words,
        "boxes": boxes,
        "engine": engine.info,
    }
    result["model"] = get_model_info(model_name)
    return result
