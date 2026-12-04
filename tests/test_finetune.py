import json

from docvision.feedback.finetune import _align_feedback, finetune


def _feedback_record():
    return {
        "image_hash": "a" * 64,
        "prediction": {
            "ocr": {
                "words": ["Coffee", "3.50", "TOTAL", "3.50"],
                "boxes": [
                    [50, 100, 180, 130],
                    [800, 100, 900, 130],
                    [500, 800, 650, 830],
                    [800, 800, 900, 830],
                ],
            }
        },
        "correction": {
            "menu": [{"name": {"text": "Coffee"}, "price": {"text": "3.50"}}],
            "total": {"text": "3.50"},
        },
    }


def test_align_feedback_labels_repeated_values_by_occurrence():
    example = _align_feedback(_feedback_record())

    assert example is not None
    assert example["labels"] == [
        "B-ITEM_NAME",
        "B-PRICE",
        "O",
        "B-TOTAL",
    ]


def test_finetune_previews_when_no_checkpoint_is_configured(tmp_path):
    feedback_path = tmp_path / "corrections.jsonl"
    feedback_path.write_text(
        json.dumps(_feedback_record()) + "\n",
        encoding="utf-8",
    )

    result = finetune(feedback_path=feedback_path, checkpoint_dir=None)

    assert result["mode"] == "dry_run"
    assert result["corrections"] == 1
    assert result["trainable_examples"] == 1
    assert "checkpoint" in result["reason"].casefold()
