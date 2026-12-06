import unittest

from docvision.postprocess.decode import decode, parse_amount


class DecodeTests(unittest.TestCase):

    def test_currency_formats(self):
        for text, expected in [
            ("1.000", 1000),
            ("Rp 1.000,50", 1000.5),
            ("(1,200.50)", -1200.5),
            ("4.25", 4.25),
            ("1.23.45", None),
            ("NaN", None),
            ("1,234,56", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_amount(text), expected)

    def test_orphan_and_provenance(self):
        spans = decode(
            ["Green", "Tea", "x", "Milk"],
            [[0, 0, 10, 10], [11, 0, 20, 10], [22, 0, 25, 10], [26, 0, 31, 10]],
            ["I-ITEM_NAME", "I-ITEM_NAME", "O", "I-ITEM_NAME"],
            [0.9, 0.6, 1, 0.8],
        )
        field = spans[0].field
        self.assertEqual(
            (field.text, field.box, field.confidence),
            ("Green Tea", [0, 0, 20, 10], 0.6),
        )
        self.assertEqual(spans[1].key, ("ITEM_NAME", (3,)))
