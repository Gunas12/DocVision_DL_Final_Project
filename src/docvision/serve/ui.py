"""Streamlit upload, review, and active-learning dashboard."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from shutil import which
from typing import Any

_MODEL_OPTIONS = ("LiLT", "LayoutLMv3-base", "XLM-R")
_MODEL_KEYS = {
    "LayoutLMv3-base": "layoutlmv3",
    "LiLT": "lilt",
    "XLM-R": "xlm-r",
}
_FIELD_COLORS = {
    "name": "#2563eb",
    "qty": "#9333ea",
    "unit_price": "#16a34a",
    "price": "#16a34a",
    "subtotal": "#f97316",
    "tax": "#f97316",
    "service": "#f97316",
    "discount": "#f97316",
    "total": "#dc2626",
}
_FEEDBACK_PATH = Path(
    os.environ.get("DOCVISION_FEEDBACK_PATH", "data/feedback/corrections.jsonl")
)
_EFFORT_PATH = Path(
    os.environ.get("DOCVISION_REVIEW_EFFORT_PATH", "runs/review_effort.json")
)
_SOURCE_ROOT = str(Path(__file__).resolve().parents[2])
if _SOURCE_ROOT not in sys.path:
    sys.path.insert(0, _SOURCE_ROOT)

from docvision.feedback.changes import changed_fields
from docvision.serve.pdf import render_pages as _pdf_pages


def _read_feedback() -> list[dict[str, Any]]:
    if not _FEEDBACK_PATH.is_file():
        return []
    records = []
    with _FEEDBACK_PATH.open(encoding="utf-8") as feedback_file:
        for line_number, line in enumerate(feedback_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid correction JSON on line {line_number} of {_FEEDBACK_PATH}."
                ) from exc
            if isinstance(record, dict):
                records.append(record)
    return records


_STAGE_NAMES = {
    "base_rows": "Row grouping",
    "base_head_rules": "Learned grouping + rules",
    "retrained_deployed": "Retrained, row grouping",
}


def _review_effort_stages(path: Path = _EFFORT_PATH) -> dict[str, float]:
    """Read ``{"stages": {"base_rows": {"field_edits_per_receipt": ...}, ...}}``."""
    if not path.is_file():
        return {}
    stages = json.loads(path.read_text(encoding="utf-8"))["stages"]
    return {
        _STAGE_NAMES.get(name, name): float(stage["field_edits_per_receipt"])
        for name, stage in stages.items()
    }


def _field_text(field: Any) -> str:
    if isinstance(field, dict):
        return str(field.get("text", ""))
    return str(field or "")


def _field_confidences(document: dict[str, Any]) -> list[float]:
    values = []
    for item in document.get("menu", []):
        if isinstance(item, dict):
            values.extend(
                float(value.get("confidence", 0.0))
                for value in item.values()
                if isinstance(value, dict)
            )
    for key in ("subtotal", "tax", "service", "discount", "total"):
        value = document.get(key)
        if isinstance(value, dict):
            values.append(float(value.get("confidence", 0.0)))
    return values


def _minimum_confidence(document: dict[str, Any]) -> float:
    return min(_field_confidences(document), default=1.0)


def _percentile(samples: list[float], percentile: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _corrected_field_counts(
    records: list[dict[str, Any]],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        prediction = record.get("prediction", {})
        correction = record.get("correction", {})
        if not isinstance(prediction, dict) or not isinstance(correction, dict):
            continue
        for path in changed_fields(prediction, correction):
            label = path.rpartition(".")[2].replace("_", " ").title()
            counts[label] = counts.get(label, 0) + 1
    return counts


def _corrections_per_document(queue: list[dict[str, Any]]) -> float | None:
    """Average number of corrected fields over the documents a reviewer has finished."""
    finished = [
        item
        for item in queue
        if item["status"] in ("Approved", "Auto-approved", "Corrected")
    ]
    if not finished:
        return None
    return sum(item.get("corrected_fields", 0) for item in finished) / len(finished)


def _document_box_entries(document: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """List (field path, value); paths match the ``field`` of a review flag."""
    entries = []
    for index, item in enumerate(document.get("menu", [])):
        if isinstance(item, dict):
            entries.extend(
                (f"menu[{index}].{key}", value)
                for key, value in item.items()
                if isinstance(value, dict) and value.get("box")
            )
    for key in ("subtotal", "tax", "service", "discount", "total"):
        value = document.get(key)
        if isinstance(value, dict) and value.get("box"):
            entries.append((key, value))
    return entries


def _box_color(
    path: str, value: dict[str, Any], flags: list[dict[str, Any]], threshold: float
) -> str:
    kinds = {
        flag.get("kind")
        for flag in flags
        if flag.get("field", "").casefold() == path.casefold()
    }
    if kinds & {"arithmetic", "format"}:
        return "#dc2626"
    if "low_confidence" in kinds or float(value.get("confidence", 0.0)) < threshold:
        return "#facc15"
    return _FIELD_COLORS.get(path.rpartition(".")[2], "#2563eb")


def _image_with_boxes(image_bytes: bytes, document: dict[str, Any], threshold: float):
    from PIL import ImageDraw

    from docvision.ocr.engine import load_image

    image = load_image(image_bytes)
    draw = ImageDraw.Draw(image)
    flags = document.get("review_flags", [])
    for path, value in _document_box_entries(document):
        x1, y1, x2, y2 = value["box"]
        bounds = (
            round(x1 * image.width / 1000),
            round(y1 * image.height / 1000),
            round(x2 * image.width / 1000),
            round(y2 * image.height / 1000),
        )
        color = _box_color(path, value, flags, threshold)
        draw.rectangle(bounds, outline=color, width=3)
    return image


def _refresh_queue(queue, threshold, rules):
    from docvision.validation.rules import validate

    for item in queue:
        if item["status"] in ("Approved", "Skipped", "Corrected"):
            continue
        result = validate(item["result"], threshold, rules)
        item["result"] = result
        item["status"] = "Needs review" if result["needs_review"] else "Auto-approved"


def _training_checkpoint():
    from docvision.pipeline.infer import _model_dir

    return _model_dir("lilt")


def _correction_document(document: dict[str, Any]) -> dict[str, Any]:
    corrected = copy.deepcopy(document)
    for item_index, item in enumerate(corrected.get("menu", [])):
        for field_name in ("name", "qty", "unit_price", "price"):
            existing = item.get(field_name)
            new_text = document["_edits"].get(
                f"menu-{item_index}-{field_name}", _field_text(existing)
            )
            if isinstance(existing, dict):
                existing["text"] = new_text
                existing["value"] = _corrected_value(field_name, new_text)
            elif new_text.strip():
                item[field_name] = {
                    "text": new_text,
                    "value": _corrected_value(field_name, new_text),
                }
    for field_name in ("subtotal", "tax", "service", "discount", "total"):
        existing = corrected.get(field_name)
        new_text = document["_edits"].get(field_name, _field_text(existing))
        if isinstance(existing, dict):
            existing["text"] = new_text
            existing["value"] = _corrected_value(field_name, new_text)
        elif new_text.strip():
            corrected[field_name] = {
                "text": new_text,
                "value": _corrected_value(field_name, new_text),
            }
    corrected.pop("_edits", None)
    return corrected


def _corrected_value(field_name: str, text: str) -> float | None:
    """Parse an edited value with the decoder, as if the model had read this text."""
    from docvision.postprocess.decode import decode

    if not text.strip():
        return None
    kind = "ITEM_NAME" if field_name == "name" else field_name.upper()
    return decode([text], [[0, 0, 0, 0]], [f"B-{kind}"], [1.0])[0].field.value


def _confidence_chip(st: Any, value: dict[str, Any], threshold: float) -> None:
    confidence = float(value.get("confidence", 0.0))
    background = "#fef3c7" if confidence < threshold else "#dcfce7"
    foreground = "#92400e" if confidence < threshold else "#166534"
    st.markdown(
        f'<span style="display:inline-block;background:{background};color:{foreground};'
        f'border-radius:999px;padding:2px 8px;font-size:0.8rem">'
        f"Confidence {confidence:.2f}</span>",
        unsafe_allow_html=True,
    )


def _default_model_index() -> int:
    """Preselect the family named by DOCVISION_MODEL_NAME, else LiLT."""
    name = os.environ.get("DOCVISION_MODEL_NAME", "lilt").casefold()
    for index, option in enumerate(_MODEL_OPTIONS):
        if name in (option.casefold(), _MODEL_KEYS[option]):
            return index
    return 0


def _model_caption(model_info: dict[str, Any]) -> str:
    if model_info["type"] == "fallback":
        return "Model: B0 rules (no checkpoint configured)"
    return f"Model: {model_info['name']}"


def _build_ocr_engine(backend: str):
    from docvision.ocr.engine import OCREngine

    return OCREngine(backend)


def _ocr_engine(st: Any, backend: str):
    """Load each OCR backend once per server process instead of once per page."""
    return st.cache_resource(show_spinner="Loading the OCR engine")(_build_ocr_engine)(
        backend
    )


def _upload_screen(
    st: Any, model_name: str, ocr_backend: str, threshold: float, rules: dict[str, bool]
) -> None:
    st.title("Upload and queue")
    uploads = st.file_uploader(
        "Add receipt images",
        type=["jpg", "jpeg", "png", "pdf"],
        accept_multiple_files=True,
    )
    st.caption(
        "Receipts only. JPG, PNG or unlocked PDF (up to 20 pages). Each page is processed separately."
    )
    if uploads and st.button("Process uploads", type="primary"):
        from docvision.pipeline.infer import infer

        ocr_engine = _ocr_engine(st, ocr_backend)
        progress = st.progress(0)
        queue = st.session_state["queue"]
        for file_index, upload in enumerate(uploads):
            contents = upload.getvalue()
            try:
                pages = (
                    _pdf_pages(contents)
                    if upload.name.casefold().endswith(".pdf")
                    else [contents]
                )
                for page_index, page in enumerate(pages, start=1):
                    started = time.perf_counter()
                    result = infer(
                        page,
                        ocr_engine=ocr_engine,
                        model_name=model_name,
                        confidence_threshold=threshold,
                        validation_options=rules,
                    )
                    latency = time.perf_counter() - started
                    result["image_hash"] = hashlib.sha256(page).hexdigest()
                    status = (
                        "Needs review"
                        if result.get("needs_review")
                        else "Auto-approved"
                    )
                    queue.append(
                        {
                            "name": (
                                f"{upload.name} · page {page_index}"
                                if len(pages) > 1
                                else upload.name
                            ),
                            "image": page,
                            "result": result,
                            "latency": latency,
                            "status": status,
                        }
                    )
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                st.error(f"Could not process {upload.name}: {exc}")
            progress.progress((file_index + 1) / len(uploads))
        progress.empty()

    queue = st.session_state["queue"]
    st.subheader("Processing queue")
    if not queue:
        st.info("Upload files and select Process uploads to start a queue.")
        return
    st.dataframe(
        [
            {
                "Document": item["name"],
                "Status": item["status"],
                "Flags": len(item["result"].get("review_flags", [])),
                "Min confidence": round(_minimum_confidence(item["result"]), 3),
                "OCR": (
                    item["result"].get("ocr", {}).get("engine", {}).get("active")
                    or item["result"].get("ocr", {}).get("engine", {}).get("requested")
                    or "unknown"
                ),
                "Latency (s)": round(item["latency"], 3),
            }
            for item in queue
        ],
        use_container_width=True,
        hide_index=True,
    )


def _review_screen(st: Any, threshold: float) -> None:
    st.title("Review")
    queue = st.session_state["queue"]
    eligible = [
        index for index, item in enumerate(queue) if item["status"] != "Skipped"
    ]
    if not eligible:
        st.info("There are no documents waiting in the review queue.")
        return
    selected = st.selectbox(
        "Document",
        eligible,
        format_func=lambda index: queue[index]["name"],
    )
    item = queue[selected]
    result = item.get("saved", item["result"])
    st.caption(item["status"] + " · " + _model_caption(result["model"]))
    if "saved" in item:
        st.caption(
            "Saved values are shown. Boxes, scores and warnings refer to the original prediction."
        )
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.image(
            _image_with_boxes(item["image"], result, threshold),
            caption=item["name"],
            use_container_width=True,
        )
        st.caption(
            "Blue: item · Purple: quantity · Green: price · Orange: subtotal/tax · "
            "Red: total · Yellow: low confidence · Red outline: validation error"
        )
    with right:
        st.subheader("Line items")
        edits: dict[str, str] = {}
        for item_index, line_item in enumerate(result.get("menu", [])):
            columns = st.columns(4)
            for column, field_name in zip(
                columns, ("name", "qty", "unit_price", "price")
            ):
                field_value = line_item.get(field_name)
                with column:
                    edits[f"menu-{item_index}-{field_name}"] = st.text_input(
                        field_name.replace("_", " ").title(),
                        value=_field_text(field_value),
                        key=f"edit-{selected}-{item_index}-{field_name}",
                    )
                    if isinstance(field_value, dict):
                        _confidence_chip(st, field_value, threshold)
        st.subheader("Totals")
        total_columns = st.columns(2)
        for index, field_name in enumerate(
            ("subtotal", "tax", "service", "discount", "total")
        ):
            field_value = result.get(field_name)
            with total_columns[index % 2]:
                edits[field_name] = st.text_input(
                    field_name.title(),
                    value=_field_text(field_value),
                    key=f"edit-{selected}-{field_name}",
                )
                if isinstance(field_value, dict):
                    _confidence_chip(st, field_value, threshold)
        if result.get("review_flags"):
            messages = [
                f"{flag.get('field', 'Document')}: {flag.get('message', 'Review required.')}"
                for flag in result["review_flags"]
            ]
            st.warning(
                "Review required\n\n"
                + "\n".join(f"- {message}" for message in messages)
            )
        feedback_count = len(_read_feedback())
        st.caption(f"Corrections stored: {feedback_count}")
        action_columns = st.columns(3)
        with action_columns[0]:
            approve = st.button("Approve", key=f"approve-{selected}")
        with action_columns[1]:
            save = st.button("Save corrections", type="primary", key=f"save-{selected}")
        with action_columns[2]:
            skip = st.button("Skip", key=f"skip-{selected}")
        edited = copy.deepcopy(result)
        edited["_edits"] = edits
        correction = _correction_document(edited)
        unsaved = changed_fields(result, correction)
        if approve and unsaved:
            st.warning(
                "Not approved: you have unsaved edits. Select Save corrections to keep them."
            )
        elif approve:
            item["status"] = "Corrected" if item.get("corrected_fields") else "Approved"
            st.rerun()
        if skip:
            item["status"] = "Skipped"
            st.rerun()
        if save:
            from docvision.feedback.store import store_correction

            if unsaved:
                store_correction(result["image_hash"], item["result"], correction)
                item["saved"] = correction
            elif "saved" in item:
                return
            item["corrected_fields"] = len(changed_fields(item["result"], correction))
            item["status"] = "Corrected" if item["corrected_fields"] else "Approved"
            st.rerun()


def _dashboard(st: Any) -> None:
    st.title("Dashboard")
    queue = st.session_state["queue"]
    feedback = _read_feedback()
    processed = len(queue)
    auto_approved = sum(item["status"] == "Auto-approved" for item in queue)
    latencies = [float(item["latency"]) for item in queue]
    effort = _corrections_per_document(queue)
    kpis = st.columns(5)
    kpis[0].metric("Documents processed", processed)
    kpis[1].metric(
        "Corrections / doc",
        "—" if effort is None else f"{effort:.2f}",
        help="Corrected fields per reviewed document in this session",
    )
    kpis[2].metric(
        "Auto-approved %",
        f"{100 * auto_approved / processed:.1f}%" if processed else "—",
    )
    kpis[3].metric(
        "Latency p50",
        f"{_percentile(latencies, 0.50):.2f}s" if latencies else "—",
    )
    kpis[4].metric(
        "Latency p95",
        f"{_percentile(latencies, 0.95):.2f}s" if latencies else "—",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Review effort comparison")
        stages = _review_effort_stages()
        if stages:
            st.bar_chart(stages, horizontal=True, sort=False)
            st.caption("Corrections per document on the held-out validation receipts.")
        else:
            st.info(
                f"No measured comparison yet. It appears here once {_EFFORT_PATH} exists."
            )
    with right:
        st.subheader("Most corrected fields")
        counts = _corrected_field_counts(feedback)
        if counts:
            st.bar_chart(counts, horizontal=True)
        else:
            st.info("Saved corrections will populate this chart.")

    corrections = len(feedback)
    st.subheader("Active learning")
    st.progress(min(corrections / 50, 1.0))
    st.caption(f"Stored corrections: {corrections} · Suggested target: 50")
    export_column, retrain_column = st.columns(2)
    with export_column:
        if feedback:
            st.download_button(
                "Export corrections",
                data="".join(
                    json.dumps(record, ensure_ascii=True) + "\n" for record in feedback
                ),
                file_name="docvision-corrections.jsonl",
                mime="application/x-ndjson",
            )
        else:
            st.button("Export corrections", disabled=True)
    with retrain_column:
        from docvision.feedback.finetune import finetune

        checkpoint = _training_checkpoint()
        if not checkpoint:
            st.info(
                "Preview only. Add a trained LiLT checkpoint to checkpoints/lilt or set DOCVISION_MODEL_DIR_LILT and restart."
            )
        aligned = 0
        if feedback:
            try:
                preview = finetune(
                    feedback_path=_FEEDBACK_PATH,
                    checkpoint_dir=checkpoint,
                    dry_run=True,
                )
                aligned = preview["trainable_examples"]
                st.write(
                    f"Aligned examples: {aligned} / {corrections}. At least two are required."
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.error(f"Could not align corrections: {exc}")
        if st.button(
            "Fine-tune LiLT on CPU",
            type="primary",
            disabled=not checkpoint or aligned < 2,
        ):
            try:
                with st.spinner("Training LiLT..."):
                    outcome = finetune(
                        feedback_path=_FEEDBACK_PATH,
                        checkpoint_dir=checkpoint,
                        dry_run=False,
                    )
                if outcome["status"] == "preview":
                    st.warning(outcome["reason"])
                else:
                    st.json(outcome)
            except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
                st.error(f"Training failed: {exc}")


def main() -> None:
    import streamlit as st

    from docvision.pipeline.infer import get_model_info

    st.set_page_config(
        page_title="DocVision Review",
        page_icon="🧾",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        "<style>.block-container{max-width:1366px;padding-top:1rem}"
        "[data-testid='stAppViewContainer']{min-height:768px}</style>",
        unsafe_allow_html=True,
    )
    st.session_state.setdefault("queue", [])

    st.sidebar.title("DocVision")
    page = st.sidebar.radio("Screen", ("Upload & Queue", "Review", "Dashboard"))

    available = [
        label
        for label in _MODEL_OPTIONS
        if get_model_info(_MODEL_KEYS[label])["type"] == "configured"
    ]
    default = _MODEL_OPTIONS[_default_model_index()]
    choices = available or ["B0 rules"]
    model_label = st.sidebar.selectbox(
        "Model",
        choices,
        index=choices.index(default) if default in choices else 0,
        disabled=not available,
    )
    model_key = _MODEL_KEYS.get(model_label, "lilt")
    engines = ["auto"]
    for engine in ("easyocr", "paddleocr"):
        if find_spec(engine) and (engine != "paddleocr" or find_spec("paddle")):
            engines.append(engine)
    if find_spec("pytesseract") and which("tesseract"):
        engines.append("tesseract")
    ocr_backend = st.sidebar.selectbox("OCR engine", engines)
    enabled = st.sidebar.checkbox("Confidence threshold", value=True)
    try:
        default_tau = float(os.environ.get("DOCVISION_REVIEW_TAU", "0.8"))
        if not 0 <= default_tau <= 1:
            raise ValueError
    except ValueError:
        default_tau = 0.8
        st.sidebar.warning("Invalid DOCVISION_REVIEW_TAU. Using 0.80.")
    threshold = st.sidebar.slider(
        "Review threshold (τ)",
        min_value=0.0,
        max_value=1.0,
        value=default_tau,
        step=0.01,
        disabled=not enabled,
        help="Higher values flag more fields for review.",
    )
    st.sidebar.subheader("Validation rules")
    rules = {
        "arithmetic": st.sidebar.checkbox("Arithmetic checks", value=True),
        "formats": st.sidebar.checkbox("Amount format checks", value=True),
        "missing_fields": st.sidebar.checkbox("Required fields", value=True),
        "confidence": enabled,
    }
    if not enabled:
        threshold = 0.0
    st.sidebar.caption(
        "Rules update unreviewed pages immediately. Model and OCR changes apply to new uploads."
    )
    _refresh_queue(st.session_state["queue"], threshold, rules)
    st.sidebar.divider()
    model_info = get_model_info(model_key)
    st.sidebar.caption(_model_caption(model_info))
    if model_info["type"] == "fallback":
        st.sidebar.caption(
            "B0 assigns 0.55 to detected fields. Try 0.50 vs 0.80. This is a fixed score, not OCR accuracy."
        )
    if page == "Upload & Queue":
        _upload_screen(
            st,
            model_key,
            ocr_backend,
            threshold,
            rules,
        )
    elif page == "Review":
        _review_screen(st, threshold)
    else:
        _dashboard(st)

    latencies = [float(item["latency"]) for item in st.session_state["queue"]]
    st.sidebar.caption(
        f"Latency p50: {(_percentile(latencies, 0.50) or 0):.2f}s"
        if latencies
        else "Latency: waiting for first document"
    )


if __name__ == "__main__":
    main()
