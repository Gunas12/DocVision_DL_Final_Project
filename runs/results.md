# Results

Owner: user#4.

## Official test

On 100 held-out CORD receipts, each learned model used its three frozen checkpoints (seeds 13, 42 and 2024). Scores are percentages, reported as mean ± sample SD across seeds. The deterministic B0 ran once.

| Model | Entity F1 (%) | Receipt tag exact match (%) |
|---|---:|---:|
| B0 rules | 61.49 | 2.00 |
| B1 BiLSTM-CRF | 88.63 ± 2.98 | 58.33 ± 7.23 |
| B2 XLM-R | 94.85 ± 0.19 | 73.00 ± 1.00 |
| M1 LayoutLMv3 | 96.77 ± 0.77 | 80.33 ± 2.31 |
| M2 LiLT | 96.29 ± 0.25 | 77.67 ± 0.58 |

LayoutLMv3 led LiLT by 0.48 points in mean test F1. The ordering reversed at seed 2024. Both layout models exceeded text-only B2 at every matched seed. With the seed-13 LiLT tagger, the three learned relation heads averaged 88.5% link F1 on test, compared with 91.7% on validation. [All 13 runs and frozen checkpoint hashes](test_final.json).

## Validation

| Model | Field F1 | Exact match | Relation F1 | CPU tagger p50 / p95 (ms) | Review effort | Run id |
|---|---|---|---|---|---|---|
| B0 Rule baseline | 0.6053 | 0.0200 | - | 0.046 / 0.117 | | [Validation counts](baseline_robustness.json) |
| B1 BiLSTM-CRF | 0.9147 ± 0.0133 | 0.6500 ± 0.0000 | - | 0.611 / 1.229 | | [3 runs](b1_validation.json) |
| B2 XLM-R (text only) | 0.9639 ± 0.0033 | 0.7900 ± 0.0173 | - | [72.94 / 121.53](b2_latency_cpu.json) | | [3 runs](b2_validation.json) |
| M1 LayoutLMv3-base | 0.9718 ± 0.0036 | 0.8233 ± 0.0153 | - | [739.21 / 992.70](layoutlmv3_latency_cpu.json) | | [3 runs](m1_validation.json) |
| M2 LiLT | 0.9731 ± 0.0004 | 0.7967 ± 0.0208 | - | [88.13 / 149.10](lilt_latency_cpu_gpu_pc.json) | | [3 runs](m2_validation.json) |

B2 and LiLT CPU timings above use the same Intel workstation. On its RTX 5070 Ti, LiLT took 15.25 ms at p50 and 18.64 ms at p95 (batch one, 500 timed predictions). [GPU measurements](lilt_latency_cuda.json). The earlier [LiLT EPYC measurement](lilt_latency_cpu.json) used a separate host.

## Simulated correction effort on the feedback holdout

| Seed-13 deployment stage | Total editable cells requiring correction | Mean edits per receipt |
|---|---:|---:|
| Base LiLT with row grouping | 389 | 7.78 |
| Base LiLT with learned grouping and rules | 320 | 6.40 |
| Retrained LiLT with row fallback and rules | 322 | 6.44 |

All three stages used the same 50 medium-noise validation holdout IDs. The reference was the original clean CORD receipt projected to the UI's editable fields. A different text value, a missing cell, or an extra cell counts as one edit. Menu row order matters. Rules flag receipts for review. They do not rewrite cells. The base relation head is tied to the original tagger weights, so the deployed retrained model falls back to row grouping. Comparing the two row-grouped outputs isolates the checkpoint change for the cell-count metric (67 fewer edits). The final two stages also differ in grouping (two additional edits after retraining and fallback). These are simulated corrections, not timed human reviews. [Per-receipt counts and checkpoint IDs](review_effort.json).

## M1 ablations on clean validation (three seeds)

| Variant | Field F1 (mean ± sample SD) | Mean paired change (percentage points) |
|---|---:|---:|
| Full M1 | 0.9718 ± 0.0036 | 0.00 |
| No word layout | 0.9604 ± 0.0029 | -1.14 |
| No image | 0.9733 ± 0.0049 | +0.15 |
| Frozen lower layers | 0.9649 ± 0.0026 | -0.69 |

[Ablation checkpoint scores](u2/ablations/ablations_validation.json). The separate LiLT link experiment measured 88.7% validation relation F1 for heuristic grouping and 91.7% for learned grouping averaged over three head seeds. [Relation results](u3-relation-lilt/validation.json).

## Robustness (OCR noise)

| Model | Clean | Low | Medium | High |
|---|---:|---:|---:|---:|
| B0 rules | 0.6053 | 0.5202 | 0.3506 | 0.1804 |
| B1 BiLSTM-CRF (mean) | 0.9147 | 0.7870 | 0.6013 | 0.4611 |
| B2 XLM-R (mean) | 0.9639 | 0.8821 | 0.7643 | 0.6108 |
| M2 LiLT (mean) | 0.9731 | 0.9171 | 0.8191 | 0.6604 |

Each column uses the same 100 validation receipts. All four models received identical perturbations at each level (noise seed 13, distractor words from training). Scores use the BIO labels surviving the simulation. Dropped words can therefore change the number of reference entities. The scores measure field tagging under simulated noise; end-to-end OCR accuracy requires evaluation against the original full transcript.

![Baseline validation robustness](baseline_robustness.png)

LiLT led B2 by 0.91 percentage points on clean receipts and by 3.49, 5.49 and 4.97 points at low, medium and high noise. This supports H4 on these simulated validation inputs. [Paired scores](tagger_robustness.json) · [Full validation rehearsal](validation_rehearsal.md).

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

## Demo CPU extraction

The warm extraction call timed by the UI took 15.56 s at p50 and 41.47 s at p95 on ten demo JPEGs. Peak process RSS was 3.85 GiB. Timing covers image decoding, EasyOCR, LiLT, the matching relation head and validation rules. Startup, uploads, browser rendering and human review are outside this interval. The percentiles summarize this ten-image set. [Raw per-image timings and environment](demo_cpu_latency.json).
