import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from docvision.models.rule_baseline import predict
from docvision.postprocess.decode import (
    decode,
    parse_amount,
    parse_quantity,
    structure,
)
from docvision.postprocess.grouping import group_items
from docvision.validation.rules import validate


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

    def test_quantity_multiplier_signs(self):
        for text in ("2", "2x", "x2", "2 X", "X 2", "2\u00d7"):
            with self.subTest(text=text):
                self.assertEqual(parse_quantity(text), 2)
        for text in ("", "x", "xx2", "2xl", "box"):
            with self.subTest(text=text):
                self.assertIsNone(parse_quantity(text))

    def test_quantity_span_with_multiplier_raises_no_format_flag(self):
        words = ["Tea", "2x", "3.000", "6.000", "6.000"]
        boxes = [[i * 100, 0, i * 100 + 50, 10] for i in range(4)] + [[300, 90, 350, 99]]
        labels = ["B-ITEM_NAME", "B-QTY", "B-UNIT_PRICE", "B-PRICE", "B-TOTAL"]
        document = structure(words, boxes, labels, [0.99] * 5)
        self.assertEqual(document.menu[0].qty.value, 2)
        self.assertEqual(validate(document.to_dict())["review_flags"], [])

    def test_unit_price_markers(self):
        box = [[0, 0, 10, 10]]
        for text in ("@15.000", "@ 15,000", "x 15.000", "15.000"):
            with self.subTest(text=text):
                span = decode([text], box, ["B-UNIT_PRICE"], [1])[0]
                self.assertEqual(span.field.value, 15000)
        self.assertIsNone(decode(["@15.000"], box, ["B-TOTAL"], [1])[0].field.value)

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

    def test_training_resume_and_checkpoint_inference(self):
        try:
            import numpy as np
            from PIL import Image

            from docvision.models.relation_head import RelationHead
            from docvision.training.train_relation import run
        except ImportError as e:
            self.skipTest(str(e))
        from unittest.mock import patch

        from docvision.pipeline.infer import infer

        words = ["Tea", "6", "Cake", "4", "10"]
        boxes = [
            [10, 0, 80, 20],
            [90, 0, 150, 20],
            [10, 100, 80, 120],
            [90, 100, 150, 120],
            [90, 200, 150, 220],
        ]
        labels = ["B-ITEM_NAME", "B-PRICE", "B-ITEM_NAME", "B-PRICE", "B-TOTAL"]
        spans = decode(words, boxes, labels, [0.95] * 5)
        vectors = np.array(boxes, dtype="float32") / 1000
        doc = {
            "gold": spans,
            "pred": spans,
            "b0": spans,
            "groups": [spans[:2], spans[2:4]],
            "hidden": vectors,
        }
        cfg = {
            "seeds": [13, 42, 2024],
            "epochs": 2,
            "learning_rate": 0.1,
            "negative_ratio": 3,
            "link_thresholds": [0.3, 0.5, 0.7],
            "review_thresholds": [0, 0.8, 1],
        }

        class OCR:
            @property
            def info(self):
                return {"active": "fixture"}

            def extract(self, image):
                return words, boxes

        def predictor(words, boxes, image, return_hidden=False):
            self.assertTrue(return_hidden)
            return {"labels": labels, "probs": [0.95] * 5, "hidden": vectors}

        with TemporaryDirectory() as d:
            root = Path(d)
            first = run([doc], [doc], cfg, root)
            self.assertEqual(first["heuristic"]["relation"]["tp"], 2)
            self.assertEqual(first["heuristic"]["relation"]["f1"], 1)
            self.assertEqual(first, run([doc], [doc], cfg, root))
            run([doc], [doc], cfg, root, "tagger-id")  # a finished run records its tagger
            self.assertEqual(
                RelationHead.load(root / "seed-13/head.npz").tagger, "tagger-id"
            )
            with patch.dict(
                "os.environ",
                {"DOCVISION_RELATION_HEAD": str(root / "seed-13/head.npz")},
            ):
                result = infer(
                    Image.new("RGB", (64, 64)), predictor=predictor, ocr_engine=OCR()
                )
            self.assertEqual(result["total"]["value"], 10)
            self.assertEqual(len(result["menu"]), 2)

    def test_swapped_prices_keep_sum_but_miss_both_links(self):
        try:
            from docvision.training.train_relation import evaluate
        except ImportError as e:
            self.skipTest(str(e))
        words = ["Tea", "6", "Cake", "4", "10", "10"]
        # Price boxes are vertically displaced. Typed word spans are still correct.
        boxes = [
            [0, 0, 15, 10],
            [20, 50, 35, 60],
            [0, 50, 15, 60],
            [20, 0, 35, 10],
            [20, 80, 35, 90],
            [20, 95, 35, 105],
        ]
        labels = [
            "B-ITEM_NAME",
            "B-PRICE",
            "B-ITEM_NAME",
            "B-PRICE",
            "B-SUBTOTAL",
            "B-TOTAL",
        ]
        spans = decode(words, boxes, labels, [0.99] * 6)
        doc = {
            "gold": spans,
            "pred": spans,
            "hidden": None,
            "groups": [spans[:2], spans[2:4]],
        }
        metrics = evaluate([doc], taus=[0.8])
        self.assertEqual(metrics["field"]["f1"], 1)
        self.assertEqual(metrics["relation"]["fp"], 2)
        self.assertEqual(metrics["relation"]["fn"], 2)
        self.assertEqual(metrics["flags"]["fn"], 1)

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

    def test_groups_links_and_portable_resume_identity(self):
        try:
            from docvision.training.train_relation import (
                gold_groups,
                links,
                run_identity,
            )
        except ImportError as exc:
            self.skipTest(str(exc))
        spans = decode(
            ["Tea", "5"],
            [[0, 0, 20, 10], [30, 0, 50, 10]],
            ["B-ITEM_NAME", "B-PRICE"],
            [1, 1],
        )
        self.assertEqual(len(links(gold_groups(spans, [7, 7]))), 1)
        self.assertFalse(links(gold_groups(spans, [-1, 7])))
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / k for k in ("machine1", "machine2")]
            for p in paths:
                p.mkdir()
                (p / "model.safetensors").write_bytes(b"unit-test")
            self.assertEqual(
                run_identity(paths[0], {}, {}), run_identity(paths[1], {}, {})
            )
            (paths[1] / "model.safetensors").write_bytes(b"different")
            self.assertNotEqual(
                run_identity(paths[0], {}, {}), run_identity(paths[1], {}, {})
            )

    def test_row_cutoff_changes_marginal_link(self):
        spans = decode(
            ["Tea", "5"],
            [[0, 0, 20, 10], [40, 8, 60, 18]],
            ["B-ITEM_NAME", "B-PRICE"],
            [1, 1],
        )
        self.assertEqual(len(group_items(spans, row_threshold=0.1)), 1)
        self.assertEqual(len(group_items(spans, row_threshold=0.3)), 2)
