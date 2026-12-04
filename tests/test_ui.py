import importlib
from pathlib import Path

import pytest

from docvision.serve.ui import _corrected_field_counts, _percentile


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
