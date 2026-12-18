import unittest

from docvision.validation.confidence import ece, scores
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

    def test_total_is_checked_against_items_without_subtotal(self):
        doc = receipt()
        del doc["subtotal"]
        self.assertFalse(validate(doc)["needs_review"])
        doc["total"] = field(99)
        self.assertEqual(
            [(f["kind"], f["field"]) for f in validate(doc)["review_flags"]],
            [("arithmetic", "TOTAL")],
        )

    def test_no_subtotal_check_needs_every_operand(self):
        unreadable_price = receipt()
        del unreadable_price["subtotal"]
        unreadable_price["menu"][1]["price"] = field(None)
        unreadable_subtotal = receipt()
        unreadable_subtotal["subtotal"] = field(None)
        for doc in (unreadable_price, unreadable_subtotal):
            doc["total"] = field(99)
            kinds = {f["kind"] for f in validate(doc)["review_flags"]}
            self.assertEqual(kinds, {"format"})

    def test_no_subtotal_check_applies_discount_and_service(self):
        doc = receipt()
        del doc["subtotal"]
        doc.update(service=field(2), discount=field(-3), total=field(10))
        self.assertFalse(validate(doc)["needs_review"])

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

    def test_metrics_examples(self):
        result = scores(6, 2, 4)
        self.assertEqual(result["precision"], 0.75)
        self.assertEqual(result["recall"], 0.6)
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertIsNone(scores(0, 0, 0)["f1"])
        self.assertAlmostEqual(ece([(0.8, True)] * 3 + [(0.8, False)]), 0.05)

    def test_ece_bin_weighting_and_cutoff_ties(self):
        from docvision.validation.confidence import select_review_cutoff

        self.assertIsNone(ece([]))
        self.assertAlmostEqual(ece([(0, True), (1, True), (1, True)]), 1 / 3)
        self.assertEqual(
            select_review_cutoff({0.8: scores(1, 1, 0), 0.5: scores(1, 0, 1)}), 0.5
        )
