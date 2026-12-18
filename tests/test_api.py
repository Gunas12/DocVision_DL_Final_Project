import importlib
import json
from io import BytesIO

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
Image = pytest.importorskip("PIL.Image")
TestClient = importlib.import_module("fastapi.testclient").TestClient
api = importlib.import_module("docvision.serve.api")


class DummyOCREngine:
    def extract(self, _image):
        return (
            ["Coffee", "3.50", "TOTAL", "3.50"],
            [
                [50, 100, 180, 130],
                [800, 100, 900, 130],
                [500, 800, 650, 830],
                [800, 800, 900, 830],
            ],
        )

    @property
    def info(self):
        return {"requested": "test", "active": "test"}


def _synthetic_receipt() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (400, 600), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_model_and_ocr():
    response = TestClient(api.app).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"]["name"]
    assert body["ocr"]["requested"]


def test_extract_returns_schema_fields_and_ocr(monkeypatch):
    monkeypatch.setattr(api, "OCR_ENGINE", DummyOCREngine())

    response = TestClient(api.app).post(
        "/extract",
        files={"file": ("receipt.png", _synthetic_receipt(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total"]["text"] == "3.50"
    assert body["total"]["value"] == 3.5
    assert body["menu"][0]["name"]["text"] == "Coffee"
    assert body["menu"][0]["price"]["box"] == [800, 100, 900, 130]
    assert body["ocr"]["words"] == ["Coffee", "3.50", "TOTAL", "3.50"]
    assert body["review_flags"]
    assert len(body["image_hash"]) == 64


def test_correct_persists_feedback_record(monkeypatch, tmp_path):
    feedback_path = tmp_path / "corrections.jsonl"
    monkeypatch.setenv("DOCVISION_FEEDBACK_PATH", str(feedback_path))

    response = TestClient(api.app).post(
        "/correct",
        json={
            "image_hash": "a" * 64,
            "prediction": {"total": "3.50"},
            "correction": {"total": "4.00"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "saved"
    record = json.loads(feedback_path.read_text(encoding="utf-8"))
    assert record["image_hash"] == "a" * 64
    assert record["correction"] == {"total": "4.00"}
    assert record["timestamp"]


def test_fallback_structure_reads_thousands_separators():
    infer = importlib.import_module("docvision.pipeline.infer")

    document = infer._fallback_structure(
        ["15.000"], [[0, 0, 10, 10]], ["B-TOTAL"], [0.9]
    )

    assert document.total.value == 15000


def test_infer_accepts_selected_model_and_validation_options():
    infer = importlib.import_module("docvision.pipeline.infer")

    def predictor(*, words, boxes, image):
        return {
            "labels": ["B-ITEM_NAME", "B-PRICE", "O", "B-TOTAL"],
            "probs": [0.98, 0.96, 0.99, 0.97],
        }

    result = infer.infer(
        _synthetic_receipt(),
        ocr_engine=DummyOCREngine(),
        predictor=predictor,
        model_name="xlm-r",
        validation_options={
            "arithmetic": False,
            "formats": False,
            "missing_fields": False,
            "confidence": False,
        },
    )

    assert result["menu"][0]["name"]["text"] == "Coffee"
    assert result["total"]["text"] == "3.50"
    assert result["review_flags"] == []
    assert result["model"]["name"] == "XLM-R"


@pytest.mark.parametrize(
    "change",
    [{"image_hash": "  "}, {"correction": {"menu": 1}}, {"prediction": {"menu": ["tea"]}}],
)
def test_correct_rejects_unusable_records(monkeypatch, tmp_path, change):
    feedback_path = tmp_path / "corrections.jsonl"
    monkeypatch.setenv("DOCVISION_FEEDBACK_PATH", str(feedback_path))
    body = {"image_hash": "a" * 64, "prediction": {}, "correction": {}, **change}

    assert TestClient(api.app).post("/correct", json=body).status_code == 422
    assert not feedback_path.exists()
