import json

import pytest

from docvision.feedback.finetune import _align_feedback, _latest_corrections, finetune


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


def _record(words, menu, **totals):
    """A correction as the review screen saves it: edited text, predicted indices."""
    fields = {
        key: {"text": text, "token_indices": indices}
        for key, (text, indices) in totals.items()
    }
    items = [
        {
            key: {"text": text, "token_indices": indices}
            for key, (text, indices) in item.items()
        }
        for item in menu
    ]
    boxes = [[0, 20 * i, 10, 20 * i + 10] for i in range(len(words))]
    return {
        "prediction": {"ocr": {"words": words, "boxes": boxes}},
        "correction": {"menu": items, **fields},
    }


def test_misread_amount_keeps_its_field_label():
    record = _record(
        ["Tea", "4.00", "Cake", "4.O0", "Total", "8.00"],
        [
            {"name": ("Tea", [0]), "price": ("4.00", [1])},
            {"name": ("Cake", [2]), "price": ("4.00", [3])},
        ],
        total=("8.00", [5]),
    )

    assert _align_feedback(record)["labels"] == [
        "B-ITEM_NAME",
        "B-PRICE",
        "B-ITEM_NAME",
        "B-PRICE",
        "O",
        "B-TOTAL",
    ]


def test_wrong_word_is_replaced_by_the_word_that_matches_the_correction():
    record = _record(["Cash", "10.00", "Total", "8.00"], [], total=("8.00", [1]))

    assert _align_feedback(record)["labels"] == ["O", "O", "O", "B-TOTAL"]


def test_record_with_a_value_missing_from_ocr_is_not_used():
    record = _record(["Tea", "4.00"], [{"name": ("Tea", [0])}], total=("98.75", []))

    assert _align_feedback(record) is None


@pytest.mark.parametrize(
    ("family", "use_image", "refused"),
    [("layoutlmv3", True, True), ("layoutlmv3", False, False), ("lilt", False, False)],
)
def test_image_based_checkpoint_is_refused(tmp_path, family, use_image, refused):
    pytest.importorskip("yaml")
    (tmp_path / "config.yaml").write_text(
        f"model: {{name: {family}}}\nablation: {{use_image: {str(use_image).lower()}}}\n",
        encoding="utf-8",
    )
    feedback_path = tmp_path / "corrections.jsonl"
    feedback_path.write_text(
        (json.dumps(_feedback_record()) + "\n") * 2, encoding="utf-8"
    )

    result = finetune(feedback_path=feedback_path, checkpoint_dir=tmp_path)

    assert result["mode"] == "dry_run"
    assert ("LiLT" in result["reason"]) is refused


def test_decimals_are_part_of_an_amount():
    record = _record(["Cash", "100", "Total", "1.00"], [], total=("1.00", [1]))

    assert _align_feedback(record)["labels"] == ["O", "O", "O", "B-TOTAL"]


def test_thousands_separator_does_not_change_an_amount():
    record = _record(["Total", "15.000"], [], total=("15000", [1]))

    assert _align_feedback(record)["labels"] == ["O", "B-TOTAL"]


def test_only_the_last_correction_of_a_page_is_used():
    first = {"image_hash": "a", "correction": 1}
    other = {"image_hash": "b", "correction": 2}
    second = {"image_hash": "a", "correction": 3}
    unnamed = {"correction": 4}

    assert _latest_corrections([first, other, second, unnamed, unnamed]) == [
        other,
        second,
        unnamed,
        unnamed,
    ]
