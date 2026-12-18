import pytest

from docvision.serve.ui import (
    _box_color,
    _corrections_per_document,
    _ocr_engine,
    _review_effort_stages,
)


def test_flag_colors_only_the_field_it_names():
    flags = [
        {"kind": "low_confidence", "field": "menu[0].price"},
        {"kind": "arithmetic", "field": "menu[0].price"},
        {"kind": "arithmetic", "field": "TOTAL"},
    ]
    sure, unsure = {"confidence": 0.99}, {"confidence": 0.5}

    assert _box_color("menu[0].price", sure, flags, 0.8) == "#dc2626"
    assert _box_color("menu[1].price", sure, flags, 0.8) == "#16a34a"
    assert _box_color("subtotal", sure, flags, 0.8) == "#f97316"
    assert _box_color("total", sure, flags, 0.8) == "#dc2626"
    assert _box_color("menu[1].name", unsure, flags, 0.8) == "#facc15"


def test_effort_averages_corrected_fields_over_reviewed_documents():
    queue = [
        {"status": "Corrected", "corrected_fields": 3},
        {"status": "Approved"},
        {"status": "Auto-approved"},
        {"status": "Needs review"},
        {"status": "Skipped"},
    ]

    assert _corrections_per_document(queue) == 1.0
    assert _corrections_per_document(queue[3:]) is None


def test_ocr_engine_is_loaded_once_per_backend():
    streamlit = pytest.importorskip("streamlit")
    pytest.importorskip("PIL")

    first = _ocr_engine(streamlit, "tesseract")

    assert _ocr_engine(streamlit, "tesseract") is first
    assert _ocr_engine(streamlit, "easyocr") is not first


def test_review_effort_stages_keep_their_order(tmp_path):
    path = tmp_path / "review_effort.json"
    assert _review_effort_stages(path) == {}
    path.write_text(
        '{"stages": [{"name": "Tagger", "corrections_per_document": 2},'
        ' {"name": "+ rules", "corrections_per_document": 1.5}]}',
        encoding="utf-8",
    )

    assert list(_review_effort_stages(path).items()) == [("Tagger", 2), ("+ rules", 1.5)]
