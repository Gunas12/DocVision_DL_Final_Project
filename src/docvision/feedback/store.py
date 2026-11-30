"""Append reviewer corrections to a JSON Lines feedback file."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_WRITE_LOCK = threading.Lock()


def store_correction(
    image_hash: str,
    prediction: dict[str, Any],
    correction: dict[str, Any],
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist one correction record and return the record written."""
    if not image_hash.strip():
        raise ValueError("image_hash must not be empty.")
    output_path = Path(
        path or os.environ.get("DOCVISION_FEEDBACK_PATH", "data/feedback/corrections.jsonl")
    )
    record = {
        "record_id": uuid.uuid4().hex,
        "image_hash": image_hash,
        "prediction": prediction,
        "correction": correction,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    serialized = json.dumps(record, ensure_ascii=True, separators=(",", ":"))
    with _WRITE_LOCK:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8", newline="\n") as feedback_file:
            feedback_file.write(serialized + "\n")
    return record
