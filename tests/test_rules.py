import unittest

from docvision.validation.rules import validate


def field(value, conf=0.99):
    return {"text": str(value), "value": value, "confidence": conf}


def receipt():
    return {
        "menu": [
            {
                "name": field("tea"),
                "qty": field(2),
                "unit_price": field(3),
                "price": field(6),
            },
            {"name": field("cake"), "price": field(4)},
        ],
        "subtotal": field(10),
        "tax": field(1),
        "total": field(11),
    }


class ReviewTests(unittest.TestCase):

    def test_clean_receipt(self):
        self.assertFalse(validate(receipt())["needs_review"])

    def test_wrong_total(self):
        doc = receipt()
        doc["total"] = field(17)
        flags = validate(doc)["review_flags"]
        self.assertEqual(
            [(f["kind"], f["field"]) for f in flags], [("arithmetic", "TOTAL")]
        )

    def test_bad_operand_and_missing(self):
        doc = receipt()
        doc["tax"] = field(None)
        doc["menu"][0]["name"] = None
        self.assertEqual(
            {f["kind"] for f in validate(doc)["review_flags"]},
            {"format", "missing_field"},
        )

    def test_discount_sign_and_partial_item(self):
        doc = receipt()
        doc.update(discount=field(-2), total=field(9))
        doc["menu"][0]["price"] = None
        self.assertFalse(validate(doc)["needs_review"])

    def test_confidence_boundary_and_toggles(self):
        doc = receipt()
        doc["total"] = field(17, 0.8)
        self.assertFalse(validate(doc, 0.8, {"arithmetic": False})["needs_review"])
        self.assertEqual(
            validate(doc, 0.81, {"arithmetic": False})["review_flags"][0]["kind"],
            "low_confidence",
        )
