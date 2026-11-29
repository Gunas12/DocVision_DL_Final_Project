# Data

Owner: user#1. Raw and processed data are never committed (`data/raw/`, `data/processed/` are git-ignored).
The split manifests in `data/splits/` are committed and frozen.

## Datasets

|            | CORD v2 (main)                                                               | DocBank subset (second dataset)                                                     |
| ---------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Content    | Indonesian shop and restaurant receipts                                      | arXiv papers (2014-2018), page layout                                               |
| Source     | `naver-clova-ix/cord-v2` on Hugging Face (original: github.com/clovaai/cord) | `liminghao1630/DocBank` on Hugging Face (original: github.com/doc-analysis/DocBank) |
| Licence    | CC BY 4.0                                                                    | Apache-2.0                                                                          |
| Size       | 1,000 receipts                                                               | 500,000 pages in the full dataset; we use a 12,000-page subset                      |
| Split      | official 800 / 100 / 100 (train / validation / test), not re-sampled         | own seeded subset 10,000 / 1,000 / 1,000 pages                                      |
| Annotation | word text, box, field category, line-item group                              | token text, box, layout class                                                       |
| Used for   | tagger, relation head, validation, review UI                                 | tagger only (layout generalisation, scale)                                          |

Licences were read from the dataset cards; check the original repositories once more before submission.
Pretrained weights keep their own licences (LayoutLMv3 weights are non-commercial, see the model card).

DocBank has no line items, amounts or arithmetic, so the relation head and the validation rules are
evaluated on CORD only.

Citations:

- Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", Document Intelligence Workshop at NeurIPS 2019.
- Li et al., "DocBank: A Benchmark Dataset for Document Layout Analysis", COLING 2020 (arXiv:2006.01038).

## Download and prepare

```bash
python scripts/download_data.py                 # CORD v2 -> data/raw/cord-v2 (about 2.3 GB)
python scripts/download_data.py --docbank-txt   # DocBank annotations -> data/raw/docbank (3.2 GB, no images)
```

The frozen splits are already committed, so no further preparation is needed. They were created with:

```bash
python scripts/make_cord_split.py               # writes data/splits/cord_split_v1.json
python scripts/prepare_docbank_subset.py        # writes data/splits/docbank_subset_v1.json (seed 13)
```

Both scripts refuse to overwrite an existing manifest.

## Splits and leakage control

- **CORD:** the manifest lists every sample id and a content hash. `tests/test_data.py` checks that the three
  splits do not overlap and that no receipt appears twice across splits.
- **DocBank:** pages are selected at document level. All pages of one paper stay in one split, so neighbouring
  pages of a paper cannot leak from train into validation or test. The full archive has no official split list, so this
  is our own subset, not the official DocBank split.
- Hyperparameters, model choice and the review threshold are chosen on validation only. No model is trained or
  evaluated on test before test day. The CORD test labels were read only for integrity checks and the descriptive
  counts above; the DocBank test pages are not read at all (`prepare_docbank_subset.py` computes statistics on train
  and validation only). Model scores on test are produced once, on test day.

## DocBank subset statistics (seed 13)

|                     | train     | validation | test     |
| ------------------- | --------- | ---------- | -------- |
| Pages               | 10,000    | 1,000      | 1,000    |
| Documents           | 3,150     | 320        | 321      |
| Words               | 6,987,109 | 884,176    | not read |
| Mean words per page | 698.7     | 884.2      | not read |

Pages are longer than the 512-token model input, so they are split into windows.
The largest box coordinate is 1000 (boxes are already on the 0-1000 scale). We observed 13 label classes
(the dataset card text says 12, its table lists 13).

Label counts (words) in train: paragraph 5,568,177 · equation 379,518 · reference 353,186 · caption 164,351 ·
list 141,732 · figure 121,935 · table 90,424 · abstract 85,417 · footer 31,679 · section 29,843 · author 15,447 ·
title 4,820 · date 580.

The classes are very imbalanced (`paragraph` is about 80% of all words), so DocBank results are reported with
per-class and macro F1, not accuracy alone.

## CORD statistics

Entities per field (a field value is one entity; produced by `scripts/eda_cord.py`):

| Field      | train | validation | test |
| ---------- | ----- | ---------- | ---- |
| ITEM_NAME  | 2100  | 222        | 251  |
| QTY        | 1902  | 210        | 220  |
| UNIT_PRICE | 620   | 50         | 67   |
| PRICE      | 2093  | 220        | 246  |
| SUBTOTAL   | 538   | 67         | 66   |
| TAX        | 360   | 47         | 44   |
| SERVICE    | 98    | 13         | 12   |
| DISCOUNT   | 63    | 6          | 6    |
| TOTAL      | 780   | 98         | 95   |

Receipt statistics:

| Split      | Receipts | Words/receipt (mean / max) | Items/receipt (mean) | No TOTAL | Item/group mismatch |
| ---------- | -------- | -------------------------- | -------------------- | -------- | ------------------- |
| train      | 800      | 24.2 / 135                 | 2.6                  | 21       | 3                   |
| validation | 100      | 21.9 / 70                  | 2.2                  | 2        | 1                   |
| test       | 100      | 23.6 / 66                  | 2.5                  | 5        | 0                   |

Notes:

- Class balance: `UNIT_PRICE`, `SERVICE` and `DISCOUNT` are rare (63 to 620 entities in train), so their F1 is
  noisy. We report per-field F1 and mean +- std over three seeds, not only a micro average.
- A few receipts have no labelled TOTAL (21 of 800 in train). The "required field" validation rule must not
  treat this as a model error on its own.
- "Item/group mismatch" counts receipts where the number of line items and the number of CORD `group_id`
  values disagree (4 of 1,000). Relation labels come from `group_id`, so these are a small source of label noise.
- Receipts are short (about 24 words on average, at most 135), so no windowing is needed for CORD.

## OCR-noisy evaluation set

`python scripts/make_noisy_eval.py` creates noisy copies of the CORD validation split at three levels
(low / medium / high) in `data/processed/noisy_eval/`. The levels were chosen a priori, not tuned on test.
The test variant is created only on test day.
