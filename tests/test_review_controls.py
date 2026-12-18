import pytest

from docvision.serve.pdf import render_pages
from docvision.serve.ui import _refresh_queue, _training_checkpoint


def test_pdf_pages_without_poppler(monkeypatch):
    pdf = pytest.importorskip("pymupdf")
    monkeypatch.setenv("PATH", "")
    with pdf.open() as document:
        document.new_page(width=100, height=200)
        document.new_page(width=200, height=100)
        pages = render_pages(document.tobytes())
        assert len(pages) == 2
        assert all(data.startswith(b"\x89PNG") for data in pages)
        assert pdf.Pixmap(pages[0]).height > pdf.Pixmap(pages[1]).height
        protected = document.tobytes(
            encryption=pdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="owner"
        )
        with pytest.raises(ValueError, match="Unlock"):
            render_pages(protected)
        for _ in range(19):
            document.new_page()
        with pytest.raises(ValueError, match="20"):
            render_pages(document.tobytes())
    with pytest.raises((RuntimeError, ValueError, OSError)):
        render_pages(b"invalid")


def test_slider_revalidates_and_preserves_human_decisions():
    doc = {"total": {"value": 3, "confidence": 0.55}}
    item = {"result": doc, "status": "Auto-approved"}
    queue = [item] + [
        {"result": doc, "status": status}
        for status in ("Approved", "Corrected", "Skipped")
    ]
    for threshold, enabled, review in [
        (0.8, True, True),
        (0.55, True, False),
        (0.99, False, False),
    ]:
        _refresh_queue(queue, threshold, {"confidence": enabled})
        assert item["result"]["needs_review"] == review
        assert (item["status"] == "Needs review") == review
        assert [q["status"] for q in queue[1:]] == ["Approved", "Corrected", "Skipped"]


@pytest.mark.parametrize(
    "rule,doc",
    [
        (
            "arithmetic",
            {
                "subtotal": {"value": 4, "confidence": 1},
                "total": {"value": 3, "confidence": 1},
            },
        ),
        ("formats", {"total": {"value": None, "confidence": 1}}),
        ("missing_fields", {}),
    ],
)
def test_rule_switches(rule, doc):
    queue = [{"result": doc, "status": "Auto-approved"}]
    for enabled in [True, False]:
        _refresh_queue(queue, 0.8, {rule: enabled})
        assert queue[0]["result"]["needs_review"] == enabled


def test_checkpoint_selection(monkeypatch, tmp_path):
    pytest.importorskip("yaml")
    monkeypatch.setenv("DOCVISION_MODEL_DIR_LILT", str(tmp_path))
    assert not _training_checkpoint()
    for name in ("config.json", "labels.json", "model.safetensors"):
        (tmp_path / name).touch()
    for family in ("layoutlmv3", "lilt"):
        (tmp_path / "config.yaml").write_text(f"model:\n  name: {family}")
        assert bool(_training_checkpoint()) == (family == "lilt")
