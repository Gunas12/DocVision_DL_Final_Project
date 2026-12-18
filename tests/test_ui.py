import importlib
from pathlib import Path

import pytest

from docvision.serve.ui import (
    _corrected_field_counts,
    _correction_document,
    _percentile,
)


def test_percentile_interpolates_observed_latencies():
    assert _percentile([1.0, 3.0], 0.5) == 2.0
    assert _percentile([], 0.95) is None


def test_corrected_field_counts_summarizes_saved_edits():
    records = [
        {
            "prediction": {
                "menu": [{"name": {"text": "Tea"}, "price": {"text": "2.00"}}],
                "total": {"text": "2.00"},
            },
            "correction": {
                "menu": [{"name": {"text": "Coffee"}, "price": {"text": "2.50"}}],
                "total": {"text": "2.50"},
            },
        }
    ]

    assert _corrected_field_counts(records) == {
        "Name": 1,
        "Price": 1,
        "Total": 1,
    }


def test_saved_corrections_use_receipt_number_format():
    document = {
        "menu": [{"name": {"text": "7 Up"}, "qty": {"text": "1"}, "price": None}],
        "total": {"text": "15", "value": 15.0},
        "_edits": {"menu-0-qty": "2", "menu-0-price": "Rp 7.500", "total": "15.000"},
    }

    corrected = _correction_document(document)

    assert corrected["total"]["value"] == 15000
    assert corrected["menu"][0]["qty"]["value"] == 2
    assert corrected["menu"][0]["price"] == {"text": "Rp 7.500", "value": 7500}
    assert corrected["menu"][0]["name"]["value"] is None


def test_streamlit_app_renders_each_screen():
    pytest.importorskip("streamlit")
    app_test = importlib.import_module("streamlit.testing.v1").AppTest
    app_path = (
        Path(__file__).resolve().parents[1] / "src" / "docvision" / "serve" / "ui.py"
    )
    app = app_test.from_file(str(app_path), default_timeout=20).run()

    assert not app.exception
    app.radio[0].set_value("Review").run()
    assert not app.exception
    app.radio[0].set_value("Dashboard").run()
    assert not app.exception


def test_approve_does_not_discard_unsaved_edits():
    pytest.importorskip("streamlit")
    from io import BytesIO

    image_module = pytest.importorskip("PIL.Image")
    app_test = importlib.import_module("streamlit.testing.v1").AppTest
    app_path = (
        Path(__file__).resolve().parents[1] / "src" / "docvision" / "serve" / "ui.py"
    )
    page = BytesIO()
    image_module.new("RGB", (40, 60), "white").save(page, format="PNG")
    total = {"text": "8.00", "value": 8.0, "confidence": 0.3, "box": [0, 0, 9, 9]}
    app = app_test.from_file(str(app_path), default_timeout=20)
    app.session_state["queue"] = [
        {
            "name": "receipt.png",
            "image": page.getvalue(),
            "result": {
                "menu": [],
                "total": total,
                "model": {"name": "B0", "type": "fallback"},
                "image_hash": "a" * 64,
            },
            "latency": 0.1,
            "status": "Needs review",
        }
    ]
    app.run()
    app.radio[0].set_value("Review").run()
    app.text_input(key="edit-0-total").set_value("9.00").run()
    app.button(key="approve-0").click().run()

    assert app.session_state["queue"][0]["status"] == "Needs review"
    assert any("unsaved" in warning.value for warning in app.warning)

    app.text_input(key="edit-0-total").set_value("8.00").run()
    app.button(key="approve-0").click().run()

    assert not app.exception
    assert app.session_state["queue"][0]["status"] == "Approved"
