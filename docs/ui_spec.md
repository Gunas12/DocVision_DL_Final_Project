# DocVision Review UI

Owner: user#5. Run the application with `streamlit run src/docvision/serve/ui.py`.
The interface uses Streamlit's wide layout with a 1366 px maximum content width and is designed for a 1366x768 demo display.

## 1. Upload and queue

- Upload multiple JPG, PNG, or PDF files. Each PDF page becomes its own queue entry.
- `Process uploads` runs `pipeline/infer.py` with the selected model, OCR backend, confidence threshold, and validation rules.
- The queue reports document status (`Needs review`, `Auto-approved`, `Approved`, `Corrected`, or `Skipped`), flag count, minimum field confidence, and inference latency.
- Rules update unreviewed pages immediately. Model and OCR changes apply to new uploads. Depending on installed backends and checkpoints, sidebar controls select LayoutLMv3-base, LiLT, or XLM-R; EasyOCR, PaddleOCR, Tesseract, or automatic OCR fallback; a review threshold (tau) defaulting to `DOCVISION_REVIEW_TAU` or 0.80; and arithmetic, format, required-field, and confidence checks.
- PyMuPDF renders up to 20 unlocked pages per PDF without Poppler. Each page is capped at 2400 pixels on its longest edge.
- The sidebar reports the active model configuration, selected OCR backend, and observed p50 latency.

## 2. Review

- The left panel shows the uploaded page and overlays normalized OCR-derived field boxes.
- The right panel provides editable line-item fields and document totals, confidence values, and validation warnings.
- `Approve` accepts the result and is refused while the screen holds unsaved edits, `Save corrections` appends the prediction and corrected schema document to the feedback JSONL store, and `Skip` removes the entry from the active review list.
- A page is also flagged when a total field was read with several different values, when it is longer than the model input, or when no field was found. These flags do not depend on the rule checkboxes.
- The correction counter reports the number of stored feedback records toward the suggested 50-correction retraining point.
- `feedback/finetune.py` previews by default. Short CPU fine-tuning is opt-in and requires a configured LiLT checkpoint (corrections store no page image, so image-based LayoutLMv3 checkpoints are refused) plus at least two corrections that can be aligned to OCR words. Only the last correction of each page is used. Each set of corrections trains in its own `run-<id>` folder below the output directory, so repeating the same request resumes it and new corrections start from the original checkpoint; the result reports the folder as `checkpoint_dir`.

## 3. Dashboard

- KPI cards show documents processed, corrected fields per reviewed document in this session, auto-approved percentage, and observed latency p50/p95.
- A bar chart counts corrected fields from stored prediction/correction pairs.
- The review-effort panel reads `runs/review_effort.json`, written by `evaluation/review_effort.py`: `{"stages": [{"name": "Tagger only", "corrections_per_document": 0.0}, ...]}`. Without the file the panel says that nothing has been measured. Count corrections with `docvision.feedback.changes.changed_fields` so that the dashboard and the report share one definition.
- Active-learning progress shows stored corrections toward 50. The alignment preview runs automatically. Fine-tuning requires trained LiLT weights and two aligned examples. `Export corrections` downloads JSONL feedback.

## Color legend

| Field / state | Color |
|---|---|
| Item name | Blue |
| Quantity | Purple |
| Unit price / price | Green |
| Subtotal, tax, service, discount | Orange |
| Total | Red |
| Low confidence | Yellow |
| Arithmetic or format validation error | Red outline |
| Approved | Green status |

Validation flags remain visible as text as well as color, so the screen does not rely on color alone.

## API and module mapping

| UI action | API / module |
|---|---|
| Select model / configure inference | `pipeline/infer.py`, `models/layoutlmv3_tagger.py` checkpoint loader |
| Select OCR and show boxes | `ocr/engine.py` |
| Upload and queue documents | `pipeline/infer.py`, `POST /extract` |
| Show extracted fields and validation | `postprocess/` and `validation/` when implemented; schema-compatible fallbacks otherwise |
| Save reviewer corrections | `feedback/store.py`, `POST /correct` |
| Review-effort metrics | `runs/review_effort.json`, `feedback/changes.py` |
| Preview, fine-tune, and export | `feedback/finetune.py`, JSONL feedback store |

## Simulated corrections for the review-effort experiment

```bash
python scripts/make_noisy_eval.py
python -m docvision.feedback.simulate --tagger <LiLT checkpoint> --samples data/processed/noisy_eval/validation_medium.jsonl
python -m docvision.feedback.finetune --train --feedback data/feedback/simulated.jsonl --checkpoint <LiLT checkpoint> --output checkpoints/lilt_feedback --max-steps 100
```

`runs/u5-retrain/split.json` lists the holdout documents. All review-effort stages are scored on
these documents only. The report must call the corrections simulated.

## Live demo scenario

1. Start the API if desired and launch the Streamlit app. Select the model and OCR backend available on the demo machine.
2. Upload `docs/demo/synthetic_receipt.png` (its items do not sum to the subtotal) and a multi-page PDF, keep threshold tau at 0.80, and process the queue.
3. Open a flagged receipt, inspect colored boxes and confidence values, correct an item name or total, then select `Save corrections`.
4. Approve a second document and skip a third to demonstrate the three review outcomes.
5. Open the dashboard, inspect observed latency and correction counts, export the JSONL records, and check the aligned example count.
6. If a compatible checkpoint and enough aligned corrections are configured, opt into short CPU fine-tuning; the trainer resumes from its last checkpoint on subsequent runs.

## Windows and local demo

Run these commands from the project root in the activated virtual environment:

    python -m pip install -r requirements-demo.txt
    python -m streamlit run src/docvision/serve/ui.py

Use a trained DocVision LiLT folder with the tokenizer, config.yaml, labels.json, config.json and model weights. Place it at checkpoints/lilt or set DOCVISION_MODEL_DIR_LILT to its path before starting Streamlit. Training saves a separate checkpoint. Select the new checkpoint explicitly and restart to use it. B0 uses fixed 0.55 scores. Compare 0.50 and 0.80 on an unreviewed receipt. Arithmetic and required-field warnings are independent.

The images in docs/ui_mockups are local Streamlit captures using EasyOCR and B0. Replace them after deployment if the configured model changes. DocBank pages can test PDF rendering and OCR. The extraction schema expects receipts.
