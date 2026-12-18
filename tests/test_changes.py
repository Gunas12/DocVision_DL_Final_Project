from docvision.feedback.changes import changed_fields


def test_edited_added_and_removed_fields_are_listed():
    prediction = {
        "menu": [{"name": {"text": "Tea"}, "price": {"text": "15"}}],
        "subtotal": {"text": "15"},
        "total": {"text": "15"},
    }
    correction = {
        "menu": [
            {"name": {"text": "Tea"}, "price": {"text": "15.000"}, "qty": {"text": "1"}},
            {"name": {"text": "Cake"}},
        ],
        "total": {"text": " 15 "},
    }

    assert changed_fields(prediction, correction) == [
        "menu[0].qty",
        "menu[0].price",
        "menu[1].name",
        "subtotal",
    ]


def test_identical_documents_need_no_correction():
    document = {"menu": [{"name": {"text": "Tea"}, "qty": None}], "total": "15"}

    assert changed_fields(document, document) == []
