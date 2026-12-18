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


def test_words_follow_rows_even_when_boxes_are_slightly_tilted(monkeypatch):
    words, _ = _extract(
        monkeypatch,
        [
            ("6.000", (800, 8, 900, 28)),
            ("Cake", (100, 52, 180, 72)),
            ("Tea", (100, 12, 160, 32)),
            ("4.000", (800, 49, 900, 69)),
        ],
    )

    assert words == ["Tea", "6.000", "Cake", "4.000"]


@pytest.mark.parametrize(
    ("segment", "expected"),
    [
        ("52 . 000", ["52.000"]),
        ("Rp 1 . 250 . 000", ["Rp", "1.250.000"]),
        ("2 x 15.000", ["2", "x", "15.000"]),
        ("No. 12, Baku", ["No.", "12,", "Baku"]),
    ],
)
def test_amounts_split_by_ocr_are_kept_together(monkeypatch, segment, expected):
    words, _ = _extract(monkeypatch, [(segment, (0, 0, 500, 20))])

    assert words == expected
