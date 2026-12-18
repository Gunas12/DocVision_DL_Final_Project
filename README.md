# DocVision

Structure-aware document intelligence for receipts and invoices. DocVision reads a receipt image, extracts the
fields and line items, checks them with arithmetic rules and confidence scores, shows only the doubtful ones to a
person, and fine-tunes the model on the corrections.

Deep Learning final project (DLE-AI-202, Cohort II 2026, AI Academy), Track 3: industry product.
Release: tag `v1.0-final`.

|              |                                                                                                                                                  |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Project**  | Structure-Aware Document Intelligence                                                                                                            |
| **Topics**   | Document AI; Computer Vision; NLP; Information Extraction                                                                                        |
| **Goal**     | Build an end-to-end document extraction system that models layout and field relationships, validates outputs and incorporates review corrections |
| **Methods**  | Layout-aware Transformers; token labeling; relation extraction                                                                                   |
| **Datasets** | [CORD](https://github.com/clovaai/cord) · [DocBank](https://github.com/doc-analysis/DocBank)                                                     |
| **Metrics**  | Field F1; exact match; latency; review effort                                                                                                    |
| **Track**    | Industry product (Product / Enterprise AI)                                                                                                       |

## What it does

```mermaid
flowchart LR
    A[Receipt image] --> B[OCR: words and boxes]
    B --> C[Tagger: BIO label and probability per word]
    C --> D[Decode: fields]
    D --> E[Line items: heuristic or learned relation head]
    E --> F[Validation: arithmetic, format, confidence]
    F --> G[JSON and review flags]
    G --> H[Review UI]
    H --> I[Corrections in JSONL]
    I --> J[Fine-tune the tagger]
    J --> C
```

- **User:** an accounting operator who enters receipts by hand. **Goal:** fewer manual corrections per receipt.
- **Fields:** item name, quantity, unit price, price, subtotal, tax, service charge, discount and total (9 fields, 19 BIO tags).
- **Why not only OCR:** OCR returns text and position, not which price belongs to which item, and two swapped prices
  leave the sums unchanged. A layout-aware tagger, a line-item linker and checks on the sums address this.

## Demo screenshots

The Streamlit review UI (`streamlit run src/docvision/serve/ui.py`, or `docker compose up`) has three screens. It is
built for receipts: PDF files are accepted only as a container, and each PDF page is rendered to an image and read as a
receipt. DocBank is a second dataset used for experiments only and has no screen in the UI.

| Upload and queue                                         | Review                                                                            |
| -------------------------------------------------------- | --------------------------------------------------------------------------------- |
| ![Upload and queue](docs/ui_mockups/01_upload_queue.png) | ![Review screen with field boxes and flags](docs/ui_mockups/02_review_screen.png) |

| Dashboard                                                         |
| ----------------------------------------------------------------- |
| ![Dashboard with review effort](docs/ui_mockups/03_dashboard.png) |

## Models compared

| Id  | Model                               | Signals                       | Role                                         |
| --- | ----------------------------------- | ----------------------------- | -------------------------------------------- |
| B0  | Rule baseline                       | keywords, row geometry        | no learning, lower bound                     |
| B1  | BiLSTM-CRF (trained from scratch)   | text                          | recurrent baseline                           |
| B2  | XLM-R base                          | text                          | pretrained text-only baseline                |
| M2  | LiLT                                | text and layout               | layout-aware, MIT licence, demo model        |
| M1  | LayoutLMv3 base                     | text, layout and page image   | layout and image, weights are non-commercial |
| RH  | Relation head (logistic regression) | tagger states and box offsets | links fields into line items                 |

## Results

Validation split of CORD (100 receipts, 933 entities), mean of three seeds (13, 42, 2024), strict entity-level F1.
Validation numbers are optimistic because model and threshold choices were made on this split.
Details, per-field scores and the discussion are in the report (`report/`) and in `runs/results.md`.

| Model                | Field F1       | Note                                                       |
| -------------------- | -------------- | ---------------------------------------------------------- |
| B1 BiLSTM-CRF        | 0.915 +- 0.013 | exact match 0.65                                           |
| B2 XLM-R (text only) | 0.964 +- 0.003 |                                                            |
| M1 LayoutLMv3        | 0.972 +- 0.004 | 0.62 s per optimizer step, about half the throughput of M2 |
| M2 LiLT              | 0.973 +- 0.000 | most stable across seeds                                   |

Line-item linking on validation: link F1 88.3% (geometric heuristic) against 90.2% (learned relation head).
On the same 100 receipts the number of receipts with at least one error is 28 against 23.

What the numbers do and do not show:

- Layout helps where amounts look alike in text (subtotal, service charge, unit price). The image adds no measurable
  gain; the two layout models are not separated by the seed spread.
- The validation set is small, so one entity moves F1 by about 0.1 points. Rare fields (service charge, discount) are noisy.
- Models were trained on the clean ground-truth OCR text of CORD. The demo uses EasyOCR.
- All models share one training recipe without per-model tuning. The transformer taggers were trained on one
  RTX 5070 Ti (16 GB) with a peak memory of 2.4 to 5.2 GiB, which fits the 20 GB slice of the course; B1 was trained on CPU.

### Official test results

On 100 held-out CORD receipts, each learned model used its three frozen checkpoints (seeds 13, 42 and 2024). Scores are percentages, reported as mean ± sample SD across seeds. The deterministic B0 ran once.

| Model | Entity F1 (%) | Receipt tag exact match (%) |
|---|---:|---:|
| B0 rules | 61.49 | 2.00 |
| B1 BiLSTM-CRF | 88.63 ± 2.98 | 58.33 ± 7.23 |
| B2 XLM-R | 94.85 ± 0.19 | 73.00 ± 1.00 |
| M1 LayoutLMv3 | 96.77 ± 0.77 | 80.33 ± 2.31 |
| M2 LiLT | 96.29 ± 0.25 | 77.67 ± 0.58 |

LayoutLMv3 led LiLT by 0.48 points in mean test F1. The ordering reversed at seed 2024. Both layout models exceeded text-only B2 at every matched seed. With the seed-13 LiLT tagger, the three learned relation heads averaged 88.5% link F1 on test, compared with 91.7% on validation. [Frozen run at `7eaaa4c`](runs/test_final.json).

## Quick start

### Demo with Docker (CPU)

Trained weights are not in Git. Put them next to `docker-compose.yml`:

```
checkpoints/lilt/                    # folder written by save_pretrained
checkpoints/relation_head_lilt.npz   # relation head trained on that tagger
```

```bash
docker compose up --build
# API docs: http://localhost:8000/docs      Review UI: http://localhost:8501
```

Without the checkpoints the demo falls back to the rule baseline B0. Start the demo once with internet access so that
EasyOCR and the tokenizer download their files; they are cached in Docker volumes and work offline afterwards.
Saved corrections are appended to `data/feedback/corrections.jsonl`.
Set `DOCVISION_MODEL_NAME=layoutlmv3` (and place `checkpoints/layoutlmv3/`) to demo LayoutLMv3 instead.

### Demo on your own computer (without Docker)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run src/docvision/serve/ui.py
```

Upload receipts only (JPG, PNG or PDF); the model was not trained on other document types. PDF upload needs no extra program (PyMuPDF is installed by pip). The UI finds trained weights by itself: copy the
folders written by `train_tagger.py` anywhere below `checkpoints/` (for example `checkpoints/lilt/` for the receipt
model and `checkpoints/docbank/` for the DocBank model) and put `relation_head_lilt.npz` next to them. The sidebar shows
which checkpoint and which line-item method are in use; without a checkpoint the demo falls back to the rule
baseline B0. Set `DOCVISION_CHECKPOINTS` to search another folder.

**Retraining from corrections.** Save corrections on the Review screen, then use _Retrain model_ on the Dashboard.
It fine-tunes the LiLT checkpoint on the CPU for a few steps (resumable) and writes
`checkpoints/feedback-finetune/last`; tick _Use retrained model_ in the sidebar to try it.

### Development

```bash
make setup      # virtual environment and dependencies
make test       # pytest
make lint       # ruff
make leftovers  # check the report and slides for template text
```

### Data

```bash
make data            # CORD v2 (about 2.3 GB)
make data-docbank    # DocBank annotations (3.2 GB, no images)
```

The split manifests in `data/splits/` are committed and frozen. See [data/README.md](data/README.md) for sources,
licences, statistics and the leakage controls.

### Reproduce the headline result

```bash
make reproduce   # runs scripts/reproduce.sh: data -> train -> evaluate on validation
```

Seeds are fixed (13, 42, 2024), the environment is pinned in `requirements.txt`, and every run is tracked with MLflow
and exported to `runs/`.

## Repository layout

```
src/docvision/   data, models, training, postprocess, validation, evaluation, ocr, pipeline, feedback, serve
configs/         experiment configuration (YAML), including ablations
scripts/         data download, noisy evaluation set, reproduction, benchmarking
tests/           unit and smoke tests (CI runs ruff and pytest on every push)
runs/            exported experiment runs and the results table
report/          IEEE paper, one file per section
presentation/    Beamer slides, one file per presenter
docs/            compute plan, UI specification and mockups, contribution notes
```

## Data and licences

| Dataset | Used for                                                             | Size                                                                   | Licence    | Links                                                                                                                     |
| ------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------- |
| CORD v2 | main dataset: fields, line items, review UI                          | 1,000 receipts (official split 800 / 100 / 100)                        | CC BY 4.0  | [GitHub](https://github.com/clovaai/cord) · [Hugging Face](https://huggingface.co/datasets/naver-clova-ix/cord-v2)        |
| DocBank | second dataset: page layout tagger (experiments only, not in the UI) | own 12,000-page subset (10,000 / 1,000 / 1,000) of 500,000 arXiv pages | Apache-2.0 | [GitHub](https://github.com/doc-analysis/DocBank) · [Hugging Face](https://huggingface.co/datasets/liminghao1630/DocBank) |

| Pretrained model   | Licence                                                                                        |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| LiLT weights       | MIT                                                                                            |
| XLM-R weights      | MIT                                                                                            |
| LayoutLMv3 weights | CC BY-NC-SA 4.0 (non-commercial): fine for this academic project, not for a commercial product |

The code of this repository is released under the MIT licence (see [LICENSE](LICENSE)). The datasets and model
weights above keep their own licences. Check the dataset and model cards again before any use outside this course.

## Limitations

- Indonesian receipts only; no test on other countries, languages or invoice layouts.
- Clean OCR text during training; the effect of OCR noise is measured only through the noisy evaluation set.
- Arithmetic validation cannot detect two amounts that swapped places, because the sums stay equal.
- The correction loop is exercised with simulated corrections; its effect with real reviewers is not measured.

## Team

| Member                     | Role                                                                    |
| -------------------------- | ----------------------------------------------------------------------- |
| Mammadova, Gunash (user#1) | Lead, data, Docker, report assembly                                     |
| Muradov, Ali (user#2)      | Taggers: XLM-R, LayoutLMv3, LiLT, training                              |
| Mammadli, Esmira (user#3)  | Structure and validation: decode, relation head, rules, slides assembly |
| Askerov, Agil (user#4)     | Experiments, BiLSTM-CRF, evaluation, MLOps                              |
| Murselov, Punhan (user#5)  | Product: OCR, pipeline, API, UI, review loop                            |

Ownership of every file is in [OWNERS.md](OWNERS.md); working rules are in [CONTRIBUTING.md](CONTRIBUTING.md).
The contribution report is `contribution_report.pdf`. AI assistance is disclosed in the report (Tools and Acknowledgements).

## Citation of the datasets and models

CORD (Park et al., 2019), DocBank (Li et al., 2020), LayoutLMv3 (Huang et al., 2022), LiLT (Wang et al., 2022),
XLM-R (Conneau et al., 2020). Full references are in `report/refs.bib`.
