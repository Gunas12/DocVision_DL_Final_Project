import pytest

Image = pytest.importorskip("PIL.Image")

from docvision.ocr.engine import OCREngine


def _extract(monkeypatch, segments):
    engine = OCREngine("easyocr")
    monkeypatch.setattr(engine, "_run_backend", lambda backend, image: segments)
    return engine.extract(Image.new("RGB", (1000, 1000), "white"))


def test_segments_are_split_into_words_with_their_own_boxes(monkeypatch):
    words, boxes = _extract(monkeypatch, [("Nasi Goreng", (100, 10, 210, 30))])

    assert words == ["Nasi", "Goreng"]
    assert boxes == [[100, 10, 140, 30], [150, 10, 210, 30]]


def test_single_words_keep_their_box(monkeypatch):
    words, boxes = _extract(monkeypatch, [("15.000", (800, 10, 900, 30))])

    assert (words, boxes) == (["15.000"], [[800, 10, 900, 30]])
