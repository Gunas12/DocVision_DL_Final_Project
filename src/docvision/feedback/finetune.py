"""Short, resumable fine-tuning from reviewer corrections."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from docvision.postprocess.decode import parse_amount

_FIELD_NAMES = {
    "name": "ITEM_NAME",
    "qty": "QTY",
    "unit_price": "UNIT_PRICE",
    "price": "PRICE",
    "subtotal": "SUBTOTAL",
    "tax": "TAX",
    "service": "SERVICE",
    "discount": "DISCOUNT",
    "total": "TOTAL",
}
_ITEM_KEYS = ("name", "qty", "unit_price", "price")
_MAX_SPAN = 12  # longest corrected value, in OCR words
_MISREAD_SIMILARITY = 0.5  # share of matching characters that still counts as a misreading


def _read_corrections(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as feedback_file:
        for line_number, line in enumerate(feedback_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid feedback JSON on line {line_number} of {path}."
                ) from exc
            if not isinstance(record, dict):
                raise TypeError(f"Feedback line {line_number} must contain an object.")
            records.append(record)
    return records


def _latest_corrections(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last record of every page; a reviewer may save the same page twice."""
    latest: dict[Any, dict[str, Any]] = {}
    for position, record in enumerate(records):
        key = record.get("image_hash") or position
        latest.pop(key, None)
        latest[key] = record
    return list(latest.values())


def _run_name(examples: list[dict[str, Any]], checkpoint: Path, max_steps: int) -> str:
    """Name a run after its inputs: the same inputs resume it, new inputs start another."""
    from docvision.models.relation_head import weights_id

    inputs = json.dumps([examples, weights_id(checkpoint), max_steps], sort_keys=True)
    return f"run-{hashlib.sha256(inputs.encode()).hexdigest()[:12]}"


def _normalize_text(value: str) -> str:
    return re.sub(r"[^\w]", "", value.casefold())


def _document_values(document: dict[str, Any]) -> list[tuple[str, str, list[int]]]:
    """List (field name, text, token indices) for every non-empty corrected field."""
    values: list[tuple[str, str, list[int]]] = []

    def add(key: str, value: Any) -> None:
        indices = value.get("token_indices") or [] if isinstance(value, dict) else []
        text = value.get("text", "") if isinstance(value, dict) else value
        if isinstance(text, (str, int, float)) and str(text).strip():
            values.append((_FIELD_NAMES[key], str(text).strip(), list(indices)))

    menu = document.get("menu", [])
    for item in menu if isinstance(menu, list) else []:
        if isinstance(item, dict):
            for key in _ITEM_KEYS:
                if key in item:
                    add(key, item[key])
    for key in _FIELD_NAMES:
        if key not in _ITEM_KEYS and key in document:
            add(key, document[key])
    return values


def _joined(words: list[str], indices: list[int]) -> str:
    return " ".join(words[index] for index in indices)


def _same_text(left: str, right: str) -> bool:
    if left == right:
        return True
    amounts = [parse_amount(re.sub(r"\s*([.,])\s*", r"\1", text)) for text in (left, right)]
    if None not in amounts:
        return amounts[0] == amounts[1]  # 1.00 is not 100, but 15.000 is 15000
    normalized = _normalize_text(left)
    return bool(normalized) and normalized == _normalize_text(right)


def _free(indices: list[int], labels: list[str]) -> bool:
    return bool(indices) and all(
        0 <= index < len(labels) and labels[index] == "O" for index in indices
    )


def _assign(labels: list[str], indices: list[int], field_name: str) -> None:
    for position, index in enumerate(indices):
        labels[index] = f"{'I' if position else 'B'}-{field_name}"


def _find_words(
    text: str, words: list[str], labels: list[str], near: list[int]
) -> list[int] | None:
    """Find unclaimed neighbouring words that spell the text, nearest to the old span."""
    matches = [
        list(range(start, end))
        for start in range(len(words))
        for end in range(start + 1, min(len(words), start + _MAX_SPAN) + 1)
        if _free(list(range(start, end)), labels)
        and _same_text(text, " ".join(words[start:end]))
    ]
    origin = near[0] if near else 0
    return min(matches, key=lambda span: abs(span[0] - origin), default=None)


def _is_misread(
    text: str, words: list[str], labels: list[str], indices: list[int]
) -> bool:
    """True if the predicted words look like an OCR misreading of the corrected text."""
    if not _free(indices, labels):
        return False
    old, new = _normalize_text(_joined(words, indices)), _normalize_text(text)
    return SequenceMatcher(None, old, new).ratio() >= _MISREAD_SIMILARITY


def _align_feedback(record: dict[str, Any]) -> dict[str, Any] | None:
    prediction = record.get("prediction")
    correction = record.get("correction")
    if not isinstance(prediction, dict) or not isinstance(correction, dict):
        return None
    ocr = prediction.get("ocr")
    if not isinstance(ocr, dict):
        return None
    words, boxes = ocr.get("words"), ocr.get("boxes")
    if (
        not isinstance(words, list)
        or not words
        or not isinstance(boxes, list)
        or len(words) != len(boxes)
        or any(not isinstance(word, str) for word in words)
    ):
        return None

    labels = ["O"] * len(words)
    correction_document = correction.get("document", correction)
    if not isinstance(correction_document, dict):
        return None
    # Unchanged fields claim their words first, so that a corrected value is never
    # matched to an equal amount that belongs to another field.
    changed = []
    for field_name, text, indices in _document_values(correction_document):
        if _free(indices, labels) and _same_text(text, _joined(words, indices)):
            _assign(labels, indices, field_name)
        else:
            changed.append((field_name, text, indices))
    for field_name, text, indices in changed:
        match = _find_words(text, words, labels, indices)
        if match is None and _is_misread(text, words, labels, indices):
            match = indices
        if match is None:
            return None  # labelling the missing field as O would be a wrong target
        _assign(labels, match, field_name)

    if not any(label != "O" for label in labels):
        return None
    return {
        "words": words,
        "boxes": boxes,
        "labels": labels,
        "image": None,
    }


def _prepare_examples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        example
        for record in records
        if (example := _align_feedback(record)) is not None
    ]


def _needs_page_image(checkpoint: Path) -> bool:
    """Read the saved tagger config; only LayoutLMv3 with its image branch needs pages."""
    config_path = checkpoint / "config.yaml"
    if not config_path.is_file():
        return False
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    family = (config.get("model") or {}).get("name", "layoutlmv3")
    return family == "layoutlmv3" and (config.get("ablation") or {}).get(
        "use_image", True
    )


def finetune(
    *,
    feedback_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    device: str = "cpu",
    max_steps: int = 5,
    dry_run: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Preview corrections or train briefly and resume from the last checkpoint."""
    if max_steps < 1:
        raise ValueError("max_steps must be a positive integer.")
    source = Path(
        feedback_path
        or os.environ.get("DOCVISION_FEEDBACK_PATH", "data/feedback/corrections.jsonl")
    )
    corrections = _read_corrections(source)
    examples = _prepare_examples(_latest_corrections(corrections))
    checkpoint_value = checkpoint_dir or os.environ.get("DOCVISION_MODEL_DIR")
    checkpoint = Path(checkpoint_value) if checkpoint_value else None
    has_checkpoint = checkpoint is not None and checkpoint.is_dir()
    needs_image = has_checkpoint and _needs_page_image(checkpoint)
    can_train = has_checkpoint and not needs_image and len(examples) >= 2
    if dry_run or not can_train:
        reasons = []
        if not can_train:
            if not has_checkpoint:
                reasons.append("A trained model checkpoint is not configured.")
            if needs_image:
                reasons.append(
                    "Corrections store no page image, so this image-based checkpoint "
                    "would train on blank pages. Use a LiLT checkpoint."
                )
            if len(examples) < 2:
                reasons.append(
                    "At least two corrections with aligned OCR words are required."
                )
        return {
            "status": "preview",
            "mode": "dry_run",
            "corrections": len(corrections),
            "trainable_examples": len(examples),
            "reason": " ".join(reasons)
            or "Dry-run requested; model weights were not changed.",
        }

    if len(examples) < 2:
        raise ValueError(
            "Fine-tuning requires at least two aligned correction examples."
        )
    train_records, validation_records = examples[:-1], examples[-1:]
    target_dir = Path(
        output_dir
        or os.environ.get("DOCVISION_FINETUNE_DIR", "checkpoints/feedback-finetune")
    ) / _run_name(examples, checkpoint, max_steps)

    from docvision.models.layoutlmv3_tagger import load_tagger
    from docvision.training.trainer import Trainer

    tagger = load_tagger(checkpoint, device=device)
    epochs = math.ceil(max_steps / len(train_records))
    training_config = {
        "output_dir": str(target_dir),
        "training": {
            "max_epochs": epochs,
            "max_steps": max_steps,
            "batch_size": 1,
            "grad_accum_steps": 1,
            "eval_every_steps": max_steps,
            "save_every_steps": max_steps,
            # One validation record is too noisy to decide when to stop.
            "early_stopping_patience": epochs + 1,
        },
    }

    def token_accuracy(gold: list[list[str]], predicted: list[list[str]]) -> float:
        matches = sum(
            expected == actual
            for expected_record, actual_record in zip(gold, predicted)
            for expected, actual in zip(expected_record, actual_record)
        )
        total = sum(len(record) for record in gold)
        return matches / total if total else 0.0

    trainer = Trainer(
        tagger,
        train_records,
        validation_records,
        config=training_config,
        device=device,
        metric_fn=token_accuracy,
    )
    losses = trainer.fit(resume="auto" if resume else None)
    return {
        "status": "complete",
        "mode": "fine_tune",
        "corrections": len(corrections),
        "trainable_examples": len(examples),
        "steps": trainer.state["global_step"],
        "losses": losses,
        "checkpoint_dir": str(target_dir / "last"),
        "resumable": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    result = finetune(
        feedback_path=args.feedback,
        checkpoint_dir=args.checkpoint,
        output_dir=args.output,
        device=args.device,
        max_steps=args.max_steps,
        dry_run=not args.train,
        resume=not args.no_resume,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
