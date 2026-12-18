"""The demo must start without the trained files, which are not in Git."""

import pytest

Image = pytest.importorskip("PIL.Image")

from docvision.pipeline.infer import get_model_info, infer


class _OCR:
    @property
    def info(self):
        return {"active": "fixture"}

    def extract(self, image):
        return ["Tea", "6.00"], [[0, 0, 100, 20], [800, 0, 900, 20]]


def _infer():
    return infer(Image.new("RGB", (50, 50)), ocr_engine=_OCR(), model_name="lilt")


def test_missing_checkpoint_falls_back_to_the_rules(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCVISION_MODEL_DIR_LILT", str(tmp_path / "missing"))
    monkeypatch.delenv("DOCVISION_RELATION_HEAD", raising=False)

    assert _infer()["menu"][0]["price"]["text"] == "6.00"
    assert get_model_info("lilt")["type"] == "fallback"


def test_missing_relation_head_falls_back_to_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCVISION_RELATION_HEAD", str(tmp_path / "missing.npz"))

    def predictor(words, boxes, image):
        return {"labels": ["B-ITEM_NAME", "B-PRICE"], "probs": [0.9, 0.9]}

    result = infer(Image.new("RGB", (50, 50)), ocr_engine=_OCR(), predictor=predictor)

    assert result["menu"][0]["name"]["text"] == "Tea"
    assert result["menu"][0]["price"]["text"] == "6.00"


def test_rules_ignore_a_relation_head_made_for_a_tagger(monkeypatch, tmp_path):
    head = tmp_path / "head.npz"
    head.write_bytes(b"trained elsewhere")
    monkeypatch.setenv("DOCVISION_RELATION_HEAD", str(head))
    monkeypatch.setenv("DOCVISION_MODEL_DIR_LILT", str(tmp_path / "missing"))

    assert _infer()["menu"][0]["price"]["text"] == "6.00"
