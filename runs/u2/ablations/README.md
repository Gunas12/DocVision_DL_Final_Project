# M1 ablations on CORD validation (user#2)

Configs from Agil's branch `feat/u4-ablation-runs`; trained with `scripts/run_ablations.sh` on one RTX 5070 Ti (bf16, gradient checkpointing, save every 25 steps, every other setting inherited from M1).
Delta = ablation minus the full M1 run with the same seed (runs/m1_validation.json). Scores re-computed from each best checkpoint with `evaluation/metrics.field_scores`; they equal the logged `val_f1`.

| Run | Seed | Best step | Entity F1 | Δ F1 (pts) | Exact match | Δ EM (pts) | s/step | Peak GiB | Commit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `no_layout_seed13` | 13 | 1000 | 0.9635 | -0.72 | 0.79 | -3 | 0.66 | 2.37 | 157fecb |
| `no_image_seed13` | 13 | 1500 | 0.9786 | +0.79 | 0.86 | +4 | 0.26 | 2.35 | 157fecb |
| `frozen_lower_seed13` | 13 | 1100 | 0.9658 | -0.48 | 0.79 | -3 | 0.56 | 1.17 | 157fecb |

Best checkpoints stay on the training PC under `checkpoints/ablations/<run>/best` (LayoutLMv3 weights, CC BY-NC-SA 4.0, team only); SHA-256 values are in `ablations_validation.json`.
A profile covers the current fit only: for a resumed run it starts at `profile_start_step`.

Not included yet: no_layout_seed42: still training (0 evaluations); no_image_seed42: not started; frozen_lower_seed42: not started; no_layout_seed2024: not started; no_image_seed2024: not started; frozen_lower_seed2024: not started.
