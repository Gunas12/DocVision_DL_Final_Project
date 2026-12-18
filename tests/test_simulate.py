from dataclasses import replace

import pytest

from docvision.data.cord import CordSample
from docvision.feedback.simulate import simulate_correction, split_ids

SAMPLE = CordSample(
    sample_id="cord-validation-0000",
    split="validation",
    index=0,
    width=100,
    height=100,
    words=["Tea", "6.000", "Total", "6.000"],
    boxes=[[0, 0, 50, 10], [80, 0, 99, 10], [0, 50, 50, 60], [80, 50, 99, 60]],
    labels=["B-ITEM_NAME", "B-PRICE", "O", "B-TOTAL"],
    group_ids=[1, 1, -1, -1],
)


def _samples(count):
    return [replace(SAMPLE, sample_id=f"cord-validation-{i:04d}") for i in range(count)]


def test_halves_are_disjoint_complete_and_seeded():
    corrections, holdout = split_ids(_samples(100), seed=13)

    assert len(corrections) == len(holdout) == 50
    assert not set(corrections) & set(holdout)
    assert split_ids(reversed(_samples(100)), seed=13) == (corrections, holdout)


def test_test_split_is_rejected():
    with pytest.raises(ValueError, match="validation"):
        split_ids([replace(SAMPLE, split="test")], seed=13)


def test_wrong_prediction_yields_the_annotated_fields():
    labels = ["B-ITEM_NAME", "O", "O", "B-TOTAL"]
    prediction, correction = simulate_correction(
        SAMPLE, {"labels": labels, "probs": [0.9] * 4}
    )

    assert prediction["menu"][0]["price"] is None
    assert prediction["ocr"]["words"] == SAMPLE.words
    assert correction["menu"][0]["price"]["token_indices"] == [1]


def test_correct_or_inexpressible_receipts_are_not_stored():
    right = {"labels": SAMPLE.labels, "probs": [0.9] * 4}
    two_totals = replace(SAMPLE, labels=["B-ITEM_NAME", "B-TOTAL", "O", "B-TOTAL"])

    assert simulate_correction(SAMPLE, right) is None
    assert simulate_correction(two_totals, right) is None
