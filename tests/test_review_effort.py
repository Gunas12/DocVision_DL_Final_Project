import pytest

from docvision.evaluation.review_effort import compare_review_effort, review_effort


def row(key, predicted, correction):
    return {"image_hash": key, "prediction": predicted, "correction": correction}


def test_counts_fields_and_includes_unchanged_receipts():
    wrong = {"menu": [{"name": {"text": "tea"}}], "total": "1", "needs_review": True}
    correct = {"menu": [{"name": {"text": "Tea"}}, {"qty": 0}], "total": "10"}
    result = review_effort([row("a", wrong, correct), row("b", correct, correct)])
    assert result["field_edits_per_receipt"] == 1.5
    assert result["receipts_with_edits"] == 1
    assert result["edits_by_field"] == {"name": 1, "qty": 1, "total": 1}
    assert result["receipts_with_routing_decision"] == 1
    assert result["routing_against_field_edits"]["tp"] == 1


def test_receipt_routing_and_empty_rates():
    reference = {"total": {"text": "9", "confidence": 1}}
    records = [
        row("unchanged", {"total": {"text": "9", "confidence": 0}, "needs_review": True}, reference),
        row("missing", {"menu": [], "needs_review": False}, reference),
    ]
    result = review_effort(records)
    assert result["routing_against_field_edits"]["fp"] == result["routing_against_field_edits"]["fn"] == 1
    assert review_effort([])["field_edits_per_receipt"] is None


def test_pair_models_on_identical_references():
    gold = {"total": "4"}
    before = [row("a", {"total": "8"}, gold), row("b", gold, gold)]
    after = [row("b", gold, gold), row("a", gold, gold)]
    assert compare_review_effort(before, after)["fewer_edits_per_receipt"] == 0.5
    for invalid in [after[:1], [after[0], row("a", gold, {"total": "5"})], [after[0], after[0]]]:
        with pytest.raises(ValueError):
            compare_review_effort(before, invalid)


def test_wrapped_api_payload():
    prediction = {"document": {"total": "10"}, "needs_review": True}
    correction = {"document": {"total": "11"}}
    assert review_effort([row("r", prediction, correction)])["field_edits"] == 1


def test_whitespace_matches_ui_and_zero_is_an_edit():
    from docvision.feedback.changes import changed_fields

    original = {"menu": [{"name": " tea ", "qty": 0}], "total": {"text": " 10 "}}
    corrected = {"menu": [{"name": "tea"}], "total": "10"}
    assert changed_fields(original, corrected) == ["menu[0].qty"]
    assert review_effort([row("r", original, corrected)])["edits_by_field"] == {"qty": 1}
    assert compare_review_effort(
        [row("r", original, corrected)], [row("r", original, {**corrected, "total": "10 "})]
    )["fewer_edits_per_receipt"] == 0
