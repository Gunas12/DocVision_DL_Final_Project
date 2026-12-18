"""Offline protocol tests with synthetic receipts only."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from docvision.evaluation import evaluate as ev


class EvaluationCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(ev, "ROOT", self.root))
        self.read = self.enterContext(patch.object(ev, "load_receipts"))
        self.read.return_value = [
            {
                "words": ["Total", "10"],
                "boxes": [[0, 0, 10, 10], [20, 0, 30, 10]],
                "labels": ["O", "B-TOTAL"],
                "image": None,
            }
        ]
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(self.root),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.org",
                "commit",
                "-qm",
                "fixture",
                "--allow-empty",
            ],
            check=True,
        )

    def test_validation_cli(self):
        ev.main([])
        result = json.loads((self.root / "runs/evaluation_validation.json").read_text())
        self.assertEqual(result["runs"][0]["scores"]["micro"]["f1"], 1)
        self.assertEqual(result["receipts"], 1)
        self.assertEqual(self.read.call_args.args[1], "validation")

    def test_test_without_authorization(self):
        with self.assertRaises(SystemExit):
            ev.main(["--split", "test"])
        self.read.assert_not_called()

    def test_partial_suite_is_rejected(self):
        with self.assertRaises(SystemExit):
            ev.main(
                [
                    "--split",
                    "test",
                    "--allow-test",
                    "--frozen-commit",
                    ev.git("rev-parse", "HEAD"),
                ]
            )
        self.read.assert_not_called()

    def test_wrong_freeze_is_rejected(self):
        with self.assertRaises(SystemExit):
            ev.main(
                [
                    "--split",
                    "test",
                    "--allow-test",
                    "--frozen-commit",
                    "a" * 40,
                    "--models",
                    *ev.MODELS,
                    "--relation-plan",
                    "unused.json",
                ]
            )
        self.read.assert_not_called()

    def test_gold_is_never_passed_to_predictor(self):
        def predict(words, boxes, image):
            return {"labels": ["O"] * len(words)}

        scores = ev.score_run(self.read.return_value, predict, [])
        self.assertEqual(scores["micro"]["correct"], 0)
        self.assertEqual(scores["micro"]["support"], 1)

    def test_checkpoint_hash_changes_with_weights(self):
        folder = self.root / "best"
        folder.mkdir()
        weights = folder / "weights"
        weights.write_bytes(b"first")
        digest = ev.checkpoint_digest(folder)
        weights.write_bytes(b"second")
        self.assertNotEqual(digest, ev.checkpoint_digest(folder))

    def test_official_reservation_survives_interruption(self):
        # This protocol test interrupts before inference. Only the loader is simulated.
        self.enterContext(patch.dict(sys.modules, {"docvision.models.relation_head": Mock()}))

        folder = self.root / "checkpoints"
        for seed in ev.SEEDS:
            b1 = folder / f"b1_seed{seed}/best.pt"
            b1.parent.mkdir(parents=True)
            b1.touch()
            for name in ev.FAMILIES.values():
                (folder / f"{name}_seed{seed}/best").mkdir(parents=True)
        plan = self.root / "plan.json"
        head = folder / "fixture.npz"
        head.write_bytes(b"synthetic relation checkpoint")
        plan.write_text(
            json.dumps(
                [
                    {
                        "model": "M2",
                        "tagger_seed": 13,
                        "head_seed": seed,
                        "head": "checkpoints/fixture.npz",
                        "sha256": ev.checkpoint_digest(head),
                        "review_tau": 0.8,
                    }
                    for seed in ev.SEEDS
                ]
            )
        )
        ev.git("add", "plan.json")
        ev.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "plan",
        )
        args = [
            "--split",
            "test",
            "--allow-test",
            "--frozen-commit",
            ev.git("rev-parse", "HEAD"),
            "--models",
            *ev.MODELS,
            "--relation-plan",
            str(plan),
        ]
        self.read.side_effect = RuntimeError("synthetic interruption")
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            ev.main(args)
        with self.assertRaises(FileExistsError):
            ev.main(args)
        self.read.assert_called_once()
