# M1 ablations on CORD validation (user#2)

Configs from Agil's branch `feat/u4-ablation-runs`; trained with `scripts/run_ablations.sh` on one RTX 5070 Ti (bf16, gradient checkpointing, save every 25 steps, every other setting inherited from M1).
Delta = ablation minus the full M1 run with the same seed (runs/m1_validation.json). Scores re-computed from each best checkpoint with `evaluation/metrics.field_scores`; they equal the logged `val_f1`.

| Run | Seed | Best step | Entity F1 | Δ F1 (pts) | Exact match | Δ EM (pts) | s/step | Peak GiB | Commit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `no_layout_seed13` | 13 | 1000 | 0.9635 | -0.72 | 0.79 | -3 | 0.66 | 2.37 | 157fecb |
| `no_image_seed13` | 13 | 1500 | 0.9786 | +0.79 | 0.86 | +4 | 0.26 | 2.35 | 157fecb |
| `frozen_lower_seed13` | 13 | 1100 | 0.9658 | -0.48 | 0.79 | -3 | 0.56 | 1.17 | 157fecb |
| `no_layout_seed42` | 42 | 900 | 0.9579 | -1.11 | 0.76 | -5 | 0.62 | 2.37 | 157fecb |
| `no_image_seed42` | 42 | 1500 | 0.9722 | +0.32 | 0.83 | +2 | 0.22 | 2.35 | 157fecb |
| `frozen_lower_seed42` | 42 | 1400 | 0.9619 | -0.70 | 0.78 | -3 | 0.57 | 1.17 | 157fecb |
| `no_layout_seed2024` | 2024 | 900 | 0.9598 | -1.60 | 0.77 | -7 | 0.60 | 2.37 | 157fecb |
| `no_image_seed2024` | 2024 | 900 | 0.9691 | -0.67 | 0.81 | -3 | 0.23 | 2.35 | 157fecb |
| `frozen_lower_seed2024` | 2024 | 1000 | 0.9669 | -0.89 | 0.77 | -7 | 0.56 | 1.17 | 157fecb |

Mean and sample standard deviation over the seeds listed; entity F1 and exact match in percent.

| Model | Seeds | Entity F1 (%) | Exact match (%) | Mean Δ F1 (pts) |
|---|---|---:|---:|---:|
| Full M1 | 13, 42, 2024 | 97.18 ± 0.36 | 82.33 ± 1.53 | |
| no_layout | 13, 42, 2024 | 96.04 ± 0.29 | 77.33 ± 1.53 | -1.14 |
| no_image | 13, 42, 2024 | 97.33 ± 0.49 | 83.33 ± 2.52 | +0.15 |
| frozen_lower | 13, 42, 2024 | 96.49 ± 0.26 | 78.00 ± 1.00 | -0.69 |

Best checkpoints stay on the training PC under `checkpoints/ablations/<run>/best` (LayoutLMv3 weights, CC BY-NC-SA 4.0, team only); SHA-256 values are in `ablations_validation.json`.
A profile covers the current fit only: for a resumed run it starts at `profile_start_step`.
