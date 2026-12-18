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
        ("1,234.56", ["1,234.56"]),
        ("Rp 1.234,56", ["Rp", "1.234,56"]),
        ("20,O00", ["20,000"]),
        ("COO 12", ["COO", "12"]),
    ],
)
def test_amounts_split_by_ocr_are_kept_together(monkeypatch, segment, expected):
    words, _ = _extract(monkeypatch, [(segment, (0, 0, 500, 20))])

    assert words == expected


@pytest.mark.parametrize(
    ("segments", "expected"),
    [
        # Boxes measured with EasyOCR on demo receipts 0 and 4.
        ([("45_", (493, 679, 565, 745)), ("500", (571, 679, 669, 745))], ["45,500"]),
        ([("50.", (168, 616, 202, 648)), ("O00", (194, 606, 248, 647))], ["50.000"]),
        # The comma itself was read as a tiny "1" (demo receipt 3).
        (
            [
                ("28", (597, 186, 689, 265)),
                ("1", (685, 239, 706, 263)),
                ("00o", (699, 186, 823, 265)),
            ],
            ["28,000"],
        ),
        # Quantity and price in neighbouring columns are two values.
        ([("2", (100, 10, 110, 30)), ("500", (200, 10, 230, 30))], ["2", "500"]),
        # The same columns on different rows are two values.
        ([("45", (100, 10, 140, 30)), ("500", (141, 40, 180, 60))], ["45", "500"]),
    ],
)
def test_amount_cut_into_segments_is_rejoined(monkeypatch, segments, expected):
    words, _ = _extract(monkeypatch, segments)

    assert words == expected


def test_rejoined_amount_covers_both_boxes(monkeypatch):
    _, boxes = _extract(
        monkeypatch, [("45_", (493, 679, 565, 745)), ("500", (571, 675, 669, 740))]
    )

    assert boxes == [[493, 675, 669, 745]]
