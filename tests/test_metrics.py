import pytest

from docvision.evaluation.metrics import entity_f1, field_scores


def test_complete_fields_and_receipt_exact_match():
    gold = [["B-ITEM_NAME", "I-ITEM_NAME", "B-PRICE"], ["B-TOTAL"]]
    predicted = [["B-ITEM_NAME", "O", "B-PRICE"], ["B-TOTAL"]]
    scores = field_scores(gold, predicted)
    assert scores["micro"]["correct"] == 2
    assert scores["per_field"]["ITEM_NAME"]["f1"] == 0
    assert scores["per_field"]["PRICE"]["f1"] == 1
    assert scores["document_tag_exact_match"] == 0.5
    assert entity_f1(gold, predicted) == pytest.approx(2 / 3)


def test_same_position_on_another_receipt_is_not_a_match():
    assert entity_f1([["B-TAX"], ["O"]], [["O"], ["B-TAX"]]) == 0


def test_spurious_missing_and_illegal_inside_tag():
    gold = [["B-PRICE", "B-PRICE", "B-TAX", "O"]]
    pred = [["B-PRICE", "I-TAX", "O", "B-TOTAL"]]
    scores = field_scores(gold, pred)
    assert scores["micro"]["precision"] == 0.5
    assert scores["micro"]["recall"] == pytest.approx(1 / 3)
    assert scores["micro"]["f1"] == 0.4
    assert scores["per_field"]["TOTAL"]["support"] == 0


def test_empty_and_all_outside():
    assert entity_f1([], []) == 0
    assert field_scores([["O"]], [["O"]])["document_tag_exact_match"] == 1


@pytest.mark.parametrize("gold,pred", [([["O"]], []), ([["O"]], [[]]), ([["O"]], [["bad"]])])
def test_invalid_inputs(gold, pred):
    with pytest.raises(ValueError):
        entity_f1(gold, pred)
