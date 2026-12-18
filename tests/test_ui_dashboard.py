import pytest

from docvision.serve.ui import (
    _MODEL_OPTIONS,
    _box_color,
    _corrections_per_document,
    _default_model_index,
    _model_caption,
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
        '{"stages": {"base_rows": {"field_edits_per_receipt": 2},'
        ' "other": {"field_edits_per_receipt": 1.5}}}',
        encoding="utf-8",
    )

    assert list(_review_effort_stages(path).items()) == [
        ("Row grouping", 2),
        ("other", 1.5),
    ]


def test_model_selection_follows_the_environment(monkeypatch):
    monkeypatch.delenv("DOCVISION_MODEL_NAME", raising=False)
    assert _MODEL_OPTIONS[_default_model_index()] == "LiLT"
    monkeypatch.setenv("DOCVISION_MODEL_NAME", "layoutlmv3")
    assert _MODEL_OPTIONS[_default_model_index()] == "LayoutLMv3-base"


def test_missing_checkpoint_is_not_presented_as_a_trained_model():
    assert "B0" in _model_caption({"type": "fallback", "name": "LiLT"})
    assert _model_caption({"type": "configured", "name": "LiLT"}) == "Model: LiLT"
