"""Short, resumable fine-tuning from reviewer corrections."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from docvision.data.schema import FIELDS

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


def _normalize_text(value: str) -> str:
    return re.sub(r"[^\w]", "", value.casefold())


def _document_values(document: dict[str, Any]) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    menu = document.get("menu", [])
    if isinstance(menu, list):
        for item in menu:
            if not isinstance(item, dict):
                continue
            for key, field_name in _FIELD_NAMES.items():
                if key in item:
                    value = item[key]
                    text = value.get("text", "") if isinstance(value, dict) else value
                    if isinstance(text, (str, int, float)) and str(text).strip():
                        values.append((field_name, str(text).strip()))
    for key, field_name in _FIELD_NAMES.items():
        if key in ("name", "qty", "unit_price", "price"):
            continue
        if key in document:
            value = document[key]
            text = value.get("text", "") if isinstance(value, dict) else value
            if isinstance(text, (str, int, float)) and str(text).strip():
                values.append((field_name, str(text).strip()))
    return values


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
    normalized_words = [_normalize_text(word) for word in words]
    correction_document = correction.get("document", correction)
    if not isinstance(correction_document, dict):
        return None
    for field_name, text in _document_values(correction_document):
        if field_name not in FIELDS:
            continue
        target = _normalize_text(text)
        if not target:
            continue
        matched: list[int] | None = None
        for start in range(len(words)):
            combined = ""
            for end in range(start, min(len(words), start + 12)):
                combined += normalized_words[end]
                if combined == target:
                    candidate = list(range(start, end + 1))
                    if all(labels[index] == "O" for index in candidate):
                        matched = candidate
                    break
                if len(combined) >= len(target):
                    break
            if matched is not None:
                break
        if matched:
            labels[matched[0]] = f"B-{field_name}"
            for index in matched[1:]:
                labels[index] = f"I-{field_name}"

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
    examples = _prepare_examples(corrections)
    checkpoint_value = checkpoint_dir or os.environ.get("DOCVISION_MODEL_DIR")
    checkpoint = Path(checkpoint_value) if checkpoint_value else None
    can_train = checkpoint is not None and checkpoint.is_dir() and len(examples) >= 2
    if dry_run or not can_train:
        reasons = []
        if not can_train:
            if checkpoint is None or not checkpoint.is_dir():
                reasons.append("A trained model checkpoint is not configured.")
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
    )

    from docvision.models.layoutlmv3_tagger import load_tagger
    from docvision.training.trainer import Trainer

    tagger = load_tagger(checkpoint, device=device)
    training_config = {
        "output_dir": str(target_dir),
        "training": {
            "max_epochs": 1,
            "max_steps": max_steps,
            "batch_size": 1,
            "grad_accum_steps": 1,
            "eval_every_steps": max_steps,
            "save_every_steps": max_steps,
            "early_stopping_patience": 1,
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
