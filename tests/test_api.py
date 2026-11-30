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
