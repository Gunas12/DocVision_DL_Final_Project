# user#2 tagger runs (validation only)

Exported from the local `checkpoints/` folder on 6 Dec 2026. Every run is listed, including the overfit
sanity checks and smoke runs. Absolute paths were removed. The test split was never used.

- `metrics.jsonl`: one `run` record per start or resume (config, seed, git commit), one `train` record per
  optimizer step (loss, lr) and one `eval` record per validation pass (`val_f1`; DocBank adds macro, micro
  and per-class F1).
- `profile.json`: parameters, peak GPU memory, seconds per optimizer step and wall time (RTX 5070 Ti, bf16).
- `config.yaml`: the resolved config of the run.

`../b2_validation.json`, `../m1_validation.json` and `../m2_validation.json` re-score the `best/` checkpoint of each
full CORD run with `evaluation/metrics.field_scores` (micro and per-field F1, exact match), in the same format as
`../b1_validation.json`. The re-scored micro F1 equals the logged best `val_f1` of every run.

Validation metric: strict IOB2 entity F1 (seqeval) on the 100 CORD validation receipts; word-level macro F1
over 13 classes on the 1,000 DocBank validation pages. For a resumed run, profile.json covers only the
last segment (see docs/compute_plan.md).

The Commit column is the feature-branch commit at run time. The pull requests were squash-merged, so
these hashes are not on main. The code of these runs reached main in e6b42e7 (#8, M1 CORD), 5ca16ad
(#11, B2), b7f73ed (#12, M2) and 55a74aa (#14, DocBank).

| Run id | Model | Kind | Best validation metric | Best / last step | Params (M) | Peak GiB | s/step | Minutes | Commit |
|---|---|---|---|---|---|---|---|---|---|
| `docbank_2ep/docbank_seed13` | M1 LayoutLMv3-base (DocBank, no image) | full | word macro F1 0.8174, micro 0.9642 | 4635 / 6000 | 125.2 | 2.36 | 0.247 | 36.6 | b83ad49 |
| `docbank_seed13` | M1 LayoutLMv3-base (DocBank, no image) | full | word macro F1 0.8111, micro 0.9644 | 3000 / 3000 | 125.2 | 2.36 | 0.232 | 17.2 | 3ec3fe2 |
| `docbank_seed13_limit20` | M1 LayoutLMv3-base (DocBank, no image) | smoke | word macro F1 0.0654, micro 0.7392 | 5 / 20 | 125.2 | 2.35 | 0.304 | 0.3 | 3ec3fe2 |
| `docbank_seed13_overfit16_limit20` | M1 LayoutLMv3-base (DocBank, no image) | sanity (overfit) | word macro F1 0.2307, micro 0.9993 | 216 / 400 | 125.2 | 2.35 | 0.070 | 2.3 | 3ec3fe2 |
| `layoutlmv3_seed13` | M1 LayoutLMv3-base | full | entity F1 0.9707 | 1200 / 1500 | 125.9 | 2.37 | 0.615 | 18.8 | 5c35c69 |
| `layoutlmv3_seed13_overfit16` | M1 LayoutLMv3-base | sanity (overfit) | entity F1 1.0000 | 176 / 400 | 125.9 | 2.37 | 0.191 | 5.4 | 706e392 |
| `layoutlmv3_seed2024` | M1 LayoutLMv3-base | full | entity F1 0.9758 | 1300 / 1600 | 125.9 | 2.37 | 0.683 | 19.5 | 5c35c69, 70778b5 |
| `layoutlmv3_seed42` | M1 LayoutLMv3-base | full | entity F1 0.9689 | 800 / 1100 | 125.9 | 2.37 | 0.620 | 13.6 | 5c35c69 |
| `lilt_seed13` | M2 LiLT-RoBERTa-base | full | entity F1 0.9733 | 1000 / 1300 | 130.2 | 2.44 | 0.449 | 10.6 | 073d74c |
| `lilt_seed13_overfit16` | M2 LiLT-RoBERTa-base | sanity (overfit) | entity F1 1.0000 | 120 / 400 | 130.2 | 2.44 | 0.121 | 2.8 | 073d74c |
| `lilt_seed2024` | M2 LiLT-RoBERTa-base | full | entity F1 0.9733 | 1000 / 1300 | 130.2 | 2.44 | 0.436 | 10.4 | 073d74c |
| `lilt_seed42` | M2 LiLT-RoBERTa-base | full | entity F1 0.9726 | 900 / 1200 | 130.2 | 2.44 | 0.436 | 9.5 | 073d74c |
| `text_baseline_seed13` | B2 XLM-R-base | full | entity F1 0.9676 | 1400 / 1700 | 277.5 | 5.17 | 0.259 | 10.1 | c6d9832 |
| `text_baseline_seed13_overfit16` | B2 XLM-R-base | sanity (overfit) | entity F1 1.0000 | 136 / 400 | 277.5 | 5.17 | 0.096 | 6.2 | c6d9832 |
| `text_baseline_seed2024` | B2 XLM-R-base | full | entity F1 0.9627 | 1200 / 1500 | 277.5 | 5.17 | 0.263 | 8.9 | c6d9832 |
| `text_baseline_seed42` | B2 XLM-R-base | full | entity F1 0.9615 | 1400 / 1700 | 277.5 | 5.17 | 0.258 | 10.7 | c6d9832 |
