"""FastAPI endpoints for document extraction and reviewer corrections."""

from __future__ import annotations

import hashlib
import os
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from docvision.feedback.store import store_correction
from docvision.ocr.engine import OCREngine
from docvision.pipeline.infer import get_model_info, infer

app = FastAPI(title="DocVision API", version="0.1.0")
OCR_ENGINE = OCREngine(os.environ.get("DOCVISION_OCR_BACKEND", "auto"))


class CorrectionRequest(BaseModel):
    image_hash: str = Field(min_length=1)
    prediction: dict[str, Any]
    correction: dict[str, Any]

    @field_validator("image_hash")
    @classmethod
    def _hash_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("image_hash must not be blank")
        return value

    @field_validator("prediction", "correction")
    @classmethod
    def _menu_is_a_list_of_items(cls, value: dict[str, Any]) -> dict[str, Any]:
        menu = value.get("menu") or []
        if not isinstance(menu, list) or any(not isinstance(item, dict) for item in menu):
            raise ValueError("menu must be a list of objects")
        return value


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": get_model_info(),
        "ocr": OCR_ENGINE.info,
    }


@app.post("/extract")
async def extract(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload must be an image.")
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=422, detail="Uploaded image is empty.")
    try:
        result = infer(contents, ocr_engine=OCR_ENGINE)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    result["image_hash"] = hashlib.sha256(contents).hexdigest()
    return result


@app.post("/correct")
def correct(request: CorrectionRequest) -> dict[str, Any]:
    try:
        record = store_correction(
            request.image_hash,
            request.prediction,
            request.correction,
        )
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail="Could not persist the correction."
        ) from exc
    return {"status": "saved", "record_id": record["record_id"]}
