# Results

Owner: user#4. Validation numbers until the agreed test day; every row links to a run id exported in this folder.

## Main table

| Model | Field F1 | Exact match | Relation F1 | CPU latency (ms) | Review effort | Run id |
|---|---|---|---|---|---|---|
| B0 Rule baseline | 0.6053 | 0.0200 | - | | | [Validation counts](baseline_robustness.json) |
| B1 BiLSTM-CRF | 0.9147 ± 0.0133 | 0.6500 ± 0.0000 | - | | | [3 runs](b1_validation.json) |
| B2 XLM-R (text only) | 0.9639 ± 0.0033 | 0.7900 ± 0.0173 | - | | | [3 runs](b2_validation.json) |
| M1 LayoutLMv3-base | 0.9718 ± 0.0036 | 0.8233 ± 0.0153 | - | | | [3 runs](m1_validation.json) |
| M2 LiLT | 0.9731 ± 0.0004 | 0.7967 ± 0.0208 | - | | | [3 runs](m2_validation.json) |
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

| Baseline | Clean | Low | Medium | High |
|---|---:|---:|---:|---:|
| B0 rules | 0.6053 | 0.5202 | 0.3506 | 0.1804 |
| B1 BiLSTM-CRF (mean) | 0.9147 | 0.7870 | 0.6013 | 0.4611 |

Each column uses the same 100 validation receipts. Both models received identical perturbations at each level (noise seed 13, distractor words from training). Scores use the BIO labels surviving the simulation. Dropped words can therefore change the number of reference entities. The scores measure field tagging under simulated noise; end-to-end OCR accuracy requires evaluation against the original full transcript.

![Baseline validation robustness](baseline_robustness.png)

The JSON export includes per-field counts, exact match, and receipt IDs with the most missed and spurious entities. Regenerate from the project root with prepared CORD data and the published B1 best checkpoints:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src python -m docvision.evaluation.error_analysis
python scripts/plot_baseline_robustness.py
```

B1 reports mean ± sample standard deviation across seeds 13, 42, and 2024 on 100 validation receipts. Exact match is the fraction of receipts with every word tag correct. Each seed used its best validation-F1 checkpoint over ten epochs.

To reproduce on CPU, use the project environment and prepared CORD data. From the repository root, run the following once per seed (13, 42, 2024):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m docvision.training.train_baseline_crf --seed 13
```

B2, M1 and M2 report the same statistics on the same 100 validation receipts and seeds. Each seed used its best validation-F1 checkpoint (evaluation once per epoch, early stopping with patience 3); the JSON files re-score that checkpoint with `evaluation/metrics.field_scores`, and the micro F1 equals the logged value. Training logs of all user#2 runs are in [u2/](u2/README.md); commands, GPU memory and speed are in `docs/compute_plan.md`.
