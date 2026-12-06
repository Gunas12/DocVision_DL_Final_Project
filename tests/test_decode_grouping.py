import unittest

from docvision.models.rule_baseline import predict
from docvision.postprocess.decode import decode, parse_amount, structure
from docvision.postprocess.grouping import group_items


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

    def test_duplicate_fields_and_empty(self):
        self.assertEqual(group_items([]), [])
        spans = decode(
            ["Tea", "5", "6"],
            [[0, 0, 5, 10], [9, 0, 12, 10], [15, 0, 19, 10]],
            ["B-ITEM_NAME", "B-PRICE", "B-PRICE"],
            [1, 1, 1],
        )
        self.assertEqual(sorted(map(len, group_items(spans))), [1, 2])
        with self.assertRaises(ValueError):
            decode([], [], ["O"], [])

    def test_baseline_and_structure(self):
        words = ["Green", "Tea", "2", "3.00", "6.00", "Total", "6.00"]
        boxes = [
            [i * 80, 10 if i < 5 else 100, i * 80 + 75, 30 if i < 5 else 120]
            for i in range(7)
        ]
        document = structure(words, boxes, **predict(words, boxes))
        self.assertEqual(document.menu[0].name.text, "Green Tea")
        self.assertEqual(document.menu[0].unit_price.value, 3)
        self.assertEqual(document.total.value, 6)

    def test_rule_predictor_keywords_and_background(self):
        prediction = predict(
            ["TAX", "100", "..."], [[0, 0, 20, 10], [50, 0, 80, 10], [0, 50, 20, 60]]
        )
        self.assertEqual(
            prediction, {"labels": ["O", "B-TAX", "O"], "probs": [0, 0.55, 0]}
        )

    def test_relation_features_and_gradient(self):
        try:
            import numpy as np

            from docvision.models.relation_head import RelationHead
        except ImportError as exc:
            self.skipTest(str(exc))
        spans = decode(
            ["Tea", "5"],
            [[0, 0, 20, 10], [30, 0, 50, 10]],
            ["B-ITEM_NAME", "B-PRICE"],
            [1, 1],
        )
        head = RelationHead(1)
        x = head.features(spans, [[1], [2]], [(0, 1)])
        np.testing.assert_allclose(x[0], [1, 2, 0.03, 0, 0.03, 0, 0.03, 0, 0.03, 0])
        before = head.probabilities(x)[0]
        head.step(x, np.ones(1), 0.1)
        self.assertGreater(head.probabilities(x)[0], before)

    def test_row_cutoff_changes_marginal_link(self):
        spans = decode(
            ["Tea", "5"],
            [[0, 0, 20, 10], [40, 8, 60, 18]],
            ["B-ITEM_NAME", "B-PRICE"],
            [1, 1],
        )
        self.assertEqual(len(group_items(spans, row_threshold=0.1)), 1)
        self.assertEqual(len(group_items(spans, row_threshold=0.3)), 2)
