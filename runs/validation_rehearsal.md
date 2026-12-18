# Validation before the team freeze

At commit `b76e72e`, the full rehearsal scored 100 validation receipts. B0 ran once and B1, B2, M1 and M2 each ran at seeds 13, 42 and 2024. All 13 runs reproduced the published micro scores, per-field scores and exact tag-sequence matches. All three LiLT heads reproduced the reference relation counts and review flags. [Five-model output](evaluation_validation.json).

In the earlier partial rehearsal, the evaluator ran on 100 fingerprint-verified CORD validation receipts at commit `e05f369ff2c92ae476306319b4a89f3365e74e06`. B0 ran once. B1, M1 and M2 each ran at seeds 13, 42 and 2024. For all ten runs the micro scores, per-field scores and exact tag-sequence match agreed with the published validation references. The three LiLT relation heads used the original seed-13 tagger. Relation counts, field counts and review flags matched at their specified cutoffs. Field calibration error differed from the reference by less than 0.00000002. [Raw evaluator output](validation_rehearsal_partial.json).

| LiLT field F1 on 100 receipts | Clean | Low noise | Medium noise | High noise |
|---|---:|---:|---:|---:|
| Three-seed mean (%) | 97.31 | 91.71 | 81.91 | 66.04 |
| Sample SD (percentage points) | 0.04 | 0.62 | 1.04 | 0.80 |

Clean values come from the verified validation exports. Each noisy result comes from predictions on seed-13 perturbations, with distractors drawn from training receipts. Deleted words change the available reference entities. This measures tagging of the surviving fields under simulated OCR noise. [Per-seed scores and input digest](lilt_robustness.json).

![LiLT field F1 by simulated OCR noise level](lilt_robustness.png)

## Reproduce the paired noise comparison and full validation rehearsal

Verify the three B2 archives against the team's MANIFEST.md. Place the extracted model files under `checkpoints/text_baseline_seed{13,42,2024}/best/`. The other taggers and relation heads should be in the locations used by the evaluator and configs/relation_plan.json. Run from the repository root with the CORD train and validation data available.

```sh
PYTHONPATH=src python scripts/compare_ocr_noise.py --lilt-results runs/lilt_robustness.json
PYTHONPATH=src python -m docvision.evaluation.plots runs/tagger_robustness.json runs/tagger_robustness.png
PYTHONPATH=src python -m docvision.evaluation.evaluate --split validation --models B0 B1 B2 M1 M2 --seeds 13 42 2024 --relation-plan configs/relation_plan.json
```

The first command checks that the noisy inputs and published LiLT checkpoint IDs match the saved run before scoring B2. The last command rehearses the full suite on validation. The team will use its agreed frozen commit for the separate official test.
