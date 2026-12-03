# Compute plan

Measured memory and time budget for the token taggers (owner: user#2).
All numbers below come from `profile.json` and `metrics.jsonl` of real runs;
rows marked *estimate* are projections, not measurements.

## Hardware and software

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 GB, compute capability 12.0 |
| CPU / RAM | Intel Core i7-14700KF / 32 GB |
| OS | Windows 11 |
| Software | Python 3.12, torch 2.15.0+cu132 (CUDA 13.2), transformers 5.24.1 |

## M1 LayoutLMv3-base on CORD (29 Nov 2026)

Settings shared by all three seeds: bf16, batch size 2 x gradient accumulation 4
(effective batch 8), lr 5e-5, warmup 10 %, max length 512, image size 224,
gradient checkpointing on, early stopping patience 3, evaluation every 100
optimizer steps (one epoch = 800 training documents = 100 optimizer steps),
`last/` saved every 25 steps. Data: user#1's CORD split v1, train 800 and
validation 100 documents; the test split was not used. Code: `b4f6223`
(seed 2024's resumed segment: `70778b5`, which only changes checkpoint I/O).

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m docvision.training.train_tagger --config configs\layoutlmv3.yaml --seed 13 --device cuda --output_dir checkpoints --override precision=bf16 gradient_checkpointing=true training.batch_size=2 training.grad_accum_steps=4 training.eval_every_steps=100 training.save_every_steps=25
```

| Run id | Best val F1 (step / epoch) | Stopped at (step / epoch) | s / optimizer step | Mean epoch (s) | Fit wall time | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| `layoutlmv3_seed13` | 0.9707 (1200 / 12) | 1500 / 15 | 0.615 | 75.1 | 18.8 min | 2.37 GiB |
| `layoutlmv3_seed42` | 0.9689 (800 / 8) | 1100 / 11 | 0.620 | 74.3 | 13.6 min | 2.37 GiB |
| `layoutlmv3_seed2024` | 0.9758 (1300 / 13) | 1600 / 16 | 0.683 | 78.2 | 19.5 min * | 2.37 GiB |
| **mean +- std** | **0.9718 +- 0.0036** | | | | | |

\* Seed 2024 stopped once at step ~175-200 on a transient Windows file lock
during checkpoint rotation and was resumed with `--resume auto` from step 175.
Its profile covers only the resumed segment (steps 175 to 1600). The resumed
log has no duplicated or missing steps.

Other measurements:

- Parameters: 125.9 M. Peak GPU memory is 2.37 GiB of 16 GB, so gradient
  checkpointing is not needed on this GPU; it was kept on for all seeds so that
  timings are comparable.
- Overfit sanity check (`layoutlmv3_seed13_overfit16`, 16 training documents,
  batch 2, no accumulation, 400 steps): loss 2.98 -> 0.005, entity F1 1.0 from
  step 176, 0.19 s per optimizer step, 5.4 min wall time (mostly validation and
  checkpoint writes every 20 steps).
- Reloading each `best/` checkpoint with `load_tagger` and predicting the
  validation split in fp32 reproduces the logged best F1 exactly. GPU inference:
  20-22 documents/s (batch 8). No validation document exceeds 512 tokens.
- Disk per run: `best/` 0.48 GB (model only), `last/` 1.44 GB (with optimizer
  state, needed only for resuming).
- `samples_per_second` in `profile.json` divides by wall time, which includes
  validation and checkpoint writes; use `mean_seconds_per_optimizer_step` for
  pure training speed.

## B2 XLM-R-base text-only baseline on CORD (1 Dec 2026)

Same CORD split v1, BIO labels, Trainer and M1 hyperparameters above; the only
setting that differs is `last/` saved every 100 steps instead of 25. Images and
boxes are never used and images are never decoded: the text-only loader reads
`ground_truth` with `meta.image_size` and gives the same ids, words, labels,
group ids and boxes as the image-sized loader on all 900 train and validation
documents. Code: `c6d9832`.

XLM-R changes the backbone and tokenizer too, and its words still come in the
parser's reading order, which is computed from the boxes. This compares matched
training protocols; isolating the layout and image signals requires the M1
ablations.

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m docvision.training.train_tagger --config configs\text_baseline.yaml --seed 13 --device cuda --output_dir checkpoints --override precision=bf16 gradient_checkpointing=true training.batch_size=2 training.grad_accum_steps=4 training.eval_every_steps=100 training.save_every_steps=100
```

| Run id | Best val F1 (step / epoch) | Stopped at (step / epoch) | s / optimizer step | Mean epoch (s) | Fit wall time | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| `text_baseline_seed13` | 0.9676 (1400 / 14) | 1700 / 17 | 0.259 | 35.8 | 10.1 min | 5.17 GiB |
| `text_baseline_seed42` | 0.9615 (1400 / 14) | 1700 / 17 | 0.258 | 37.9 | 10.7 min | 5.17 GiB |
| `text_baseline_seed2024` | 0.9627 (1200 / 12) | 1500 / 15 | 0.263 | 35.5 | 8.9 min | 5.17 GiB |
| **mean +- std** | **0.9639 +- 0.0033** | | | | | |

Comparison with M1 on the same validation split:

- Entity F1 is 0.79 points lower than M1 (0.9639 vs 0.9718), and every M1 seed
  scores above every B2 seed (same seed: -0.31, -0.74 and -1.31 points). The
  validation split has 933 entities, so the gap is about 7-8 entities; the test
  day has to confirm it.
- Per field (mean F1 of the 3 seeds, B2 vs M1): SERVICE 0.792 vs 0.830
  (13 entities), SUBTOTAL 0.952 vs 0.978 (67), UNIT_PRICE 0.898 vs 0.922 (50),
  ITEM_NAME 0.957 vs 0.973 (222). QTY (0.991 vs 0.989) and PRICE (0.973 vs
  0.975) are the same. DISCOUNT 0.763 vs 0.727 rests on 6 entities.
- Parameters: 277.5 M, 2.2 times M1, mostly XLM-R's 250k-token embedding
  matrix. This explains the higher peak memory (5.17 vs 2.37 GiB).
- Speed: 0.26 s per optimizer step, 2.4 times faster than M1, because there are
  no image patches in the sequence and no image decoding. Inference reaches
  37-44 documents/s (M1: 20-22).
- Tokens: XLM-R needs fewer tokens than LayoutLMv3 (train: max 243 vs 296,
  mean 52 vs 59). No word loses all its tokens and no document is truncated.
- Overfit sanity check (`text_baseline_seed13_overfit16`): loss 2.84 -> 0.001,
  entity F1 1.0 from step 136, 0.096 s per optimizer step, 6.2 min wall time.
- Reloading each `best/` with `load_tagger` and predicting validation in fp32
  reproduces the logged best F1 exactly.

## M2 LiLT

Pending user-run measurements. Same CORD split v1, BIO labels, Trainer and M1/B2
training settings, with `last/` saved every 100 steps. Uses text and boxes without
decoding images. The checkpoint uses LayoutLMv3TokenizerFast with word boxes.
Different pretrained backbones make this a model-family comparison; isolating
individual signals requires M1 ablations.

Checkpoint: `SCUT-DLVCLab/lilt-roberta-en-base`. Licence: MIT. Weights:
`model.safetensors`, 523,070,632 bytes (0.523 GB; 498.8 MiB), plus tokenizer/config
files. Metadata supplied by the user from the Hugging Face model card and files
on 3 Dec 2026; no network requests or checkpoint downloads were made here.

| Run id | Best val F1 (step / epoch) | Stopped at (step / epoch) | s / optimizer step | Mean epoch (s) | Fit wall time | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| `lilt_seed13` | | | | | | |
| `lilt_seed42` | | | | | | |
| `lilt_seed2024` | | | | | | |

## Budget for the remaining experiments (*estimate*)

Based on 14-20 min per M1 run on this GPU:

| Experiment | Runs | Estimated GPU time |
| --- | --- | --- |
| M1 ablations: no layout, no image, frozen lower layers (3 seeds each) | 9 | 2-3 h |
| B2 XLM-R text-only baseline (3 seeds) | 3 | done: 29.7 min measured |
| M2 LiLT (3 seeds) | 3 | about 1 h |
| DocBank (max_steps budget) | 1-3 | 1-3 h |

Use `training.save_every_steps=100` for new runs: it writes `last/` once per
epoch instead of four times and lowers the chance of Windows file locks.

## Reading `profile.json`

The CLI writes `config.yaml`, `metrics.jsonl` and `profile.json` in
`<output_dir>/<config_stem>_seed<seed>`, with `_overfit<N>` for sanity runs.

| Profile key | What to record |
| --- | --- |
| `gpu_name`, `torch_version`, `cuda_version` | Actual hardware and build |
| `device`, `precision`, `parameter_count` | Model execution settings and total parameters |
| `peak_gpu_memory_bytes` | Peak allocated GPU memory; divide by 1073741824 for GiB; null on CPU |
| `mean_seconds_per_optimizer_step` | Training plus collation, including accumulated microbatches |
| `epoch_seconds` | Per-epoch wall time, including validation and checkpoint writes |
| `samples_per_second`, `samples_seen` | Training documents processed per wall-clock second and count |
| `elapsed_seconds`, `start_global_step`, `end_global_step` | Measured fit invocation and step range |

Profiling covers the current fit invocation, excluding initial dataset/model
loading. Epoch entries with `complete: false` are partial segments and must not
be reported as full-epoch timings. An already-finished resume preserves the
previous useful profile.

Validation values are the `val_f1` fields of `kind: eval` records in
`metrics.jsonl`. Overfit runs evaluate the same selected training documents;
they are sanity checks, not validation benchmarks.

M1's shared CORD loader decodes images transiently to obtain dimensions; later
batching is lazy. B2 selects only ground truth and reuses user#1's parser with
`meta.image_size`, avoiding decoding altogether. Trainer checks cheap metadata.
