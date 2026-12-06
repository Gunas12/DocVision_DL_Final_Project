# Results

Owner: user#4. Validation numbers until the agreed test day; every row links to a run id exported in this folder.

## Main table

| Model | Field F1 | Exact match | Relation F1 | CPU latency (ms) | Review effort | Run id |
|---|---|---|---|---|---|---|
| B0 Rule baseline | | | - | | | |
| B1 BiLSTM-CRF | 0.9147 ± 0.0133 | 0.6500 ± 0.0000 | - | | | [3 runs](b1_validation.json) |
| B2 XLM-R (text only) | | | - | | | |
| M1 LayoutLMv3-base | | | - | | | |
| M2 LiLT | | | - | | | |
| M1 + relation + validation | | | | | | |
| M1 + relation + validation + retrain on corrections | | | | | | |

## Ablation (3 seeds, mean +- std)

| Variant | Field F1 | Delta vs M1 |
|---|---|---|
| no layout | | |
| no image | | |
| frozen lower layers | | |
| no relation head (heuristic grouping) | | |

## Robustness (OCR noise)

| Model | Clean F1 | Noisy F1 | Delta |
|---|---|---|---|

B1 reports mean ± sample standard deviation across seeds 13, 42, and 2024 on 100 validation receipts. Exact match is the fraction of receipts with every word tag correct. Each seed used its best validation-F1 checkpoint over ten epochs.

To reproduce on CPU, use the project environment and prepared CORD data. From the repository root, run the following once per seed (13, 42, 2024):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m docvision.training.train_baseline_crf --seed 13
```
