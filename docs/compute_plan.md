# Compute plan

Measured memory and time budget for the token taggers (owner: user#2).
All numbers below come from `profile.json` and `metrics.jsonl` of real runs.
The only projection is the ablation time in the final section.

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

## M2 LiLT-RoBERTa-base on CORD (3 Dec 2026)

Same CORD split v1, BIO labels, Trainer, hyperparameters and overrides as B2
(`last/` saved every 100 steps). LiLT reads text and boxes, never images; records
come from the same image-free loader as B2, whose boxes are identical to the
image-sized loader. The checkpoint ships the LayoutLMv3 fast tokenizer, so every
sub-token gets its word's box exactly as in M1. Different pretrained backbones
make this a model-family comparison; isolating individual signals requires the
M1 ablations. Code: `073d74c`.

Checkpoint: `SCUT-DLVCLab/lilt-roberta-en-base`, MIT licence; `model.safetensors`
is 523,070,632 bytes (0.52 GB). Checked on its Hugging Face model card and
repository files on 3 Dec 2026.

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m docvision.training.train_tagger --config configs\lilt.yaml --seed 13 --device cuda --output_dir checkpoints --override precision=bf16 gradient_checkpointing=true training.batch_size=2 training.grad_accum_steps=4 training.eval_every_steps=100 training.save_every_steps=100
```

| Run id | Best val F1 (step / epoch) | Stopped at (step / epoch) | s / optimizer step | Mean epoch (s) | Fit wall time | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| `lilt_seed13` | 0.9733 (1000 / 10) | 1300 / 13 | 0.449 | 48.9 | 10.6 min | 2.44 GiB |
| `lilt_seed42` | 0.9726 (900 / 9) | 1200 / 12 | 0.436 | 47.6 | 9.5 min | 2.44 GiB |
| `lilt_seed2024` | 0.9733 (1000 / 10) | 1300 / 13 | 0.436 | 47.9 | 10.4 min | 2.44 GiB |
| **mean +- std** | **0.9731 +- 0.0004** | | | | | |

Comparison on the same validation split (entity F1, mean of 3 seeds):

| Model | Signals | Val F1 | Params | s / optimizer step | Inference (docs/s) |
| --- | --- | --- | --- | --- | --- |
| B2 XLM-R | text | 0.9639 +- 0.0033 | 277.5 M | 0.26 | 40-42 |
| M2 LiLT | text + layout | 0.9731 +- 0.0004 | 130.2 M | 0.44 | 39-42 |
| M1 LayoutLMv3 | text + layout + image | 0.9718 +- 0.0036 | 125.9 M | 0.62 | 21-24 |

- M2 vs M1: +0.13 points on average, but the same-seed differences change sign
  (+0.26, +0.37 and -0.25 points), so validation does not separate the two
  layout models. M2 is much more stable across seeds (std 0.04 vs 0.36 points).
- M2 vs B2: +0.92 points, and every M2 seed scores above every B2 seed (same
  seed: +0.57, +1.11 and +1.06 points).
- Per field (M2 vs M1): PRICE 0.989 vs 0.975 and ITEM_NAME 0.974 vs 0.973 are
  higher; SUBTOTAL 0.958 vs 0.978 and TAX 0.940 vs 0.954 are lower. UNIT_PRICE is
  0.922 for every M1 and M2 seed, so the same few UNIT_PRICE entities are missed
  by both layout models.
- Cost: about the parameter count and memory of M1, 1.4 times faster per
  optimizer step than M1 because there is no image, and 1.6-2 times faster at
  inference (all three families were timed in one reload pass, batch 8).
- Overfit sanity check (`lilt_seed13_overfit16`): loss 3.10 -> 0.001, entity F1
  1.0 from step 120, 0.121 s per optimizer step, 2.8 min wall time.
- Reloading each `best/` with `load_tagger` and predicting validation in fp32
  reproduces the logged best F1 exactly; no document is truncated.

## M1 LayoutLMv3-base on DocBank (4 Dec 2026)

LayoutLMv3 uses layout without images, the frozen
DocBank subset and all 13 labels from `DOCBANK_LABELS`. Defaults: lr 5e-5, batch
2 x accumulation 4, warmup 0.1, max length 512, 3000 optimizer steps maximum,
evaluation every 500 steps, saves every 250 steps and patience 3. Steps are a
configurable budget; use bf16 and gradient checkpointing on the GPU.

User#1's `DocBankDataset.from_split` counts tokens with the model's own fast
tokenizer and builds windows with `max_tokens=max_length-2`, overlap 0. Each word
is scored once, so aggregating windows is equivalent to aggregating pages.
An overlong word gets a separate window: its suffix is truncated, but its first
subtoken supplies the single word prediction/label. Words with no represented
token retain label 0 (DocBank has no O), probability 0 and zero hidden vectors.

Selection uses word-level macro F1 over all 13 classes (`val_f1` is its alias).
Logs also contain `val_macro_f1`, `val_micro_f1`, `val_f1_<class>` and
`eval_seconds` (prediction and scoring, excluding checkpoint saves). Absent
classes score zero, so a small overfit subset may have macro F1 below 1 even
with perfect predictions. Micro F1 equals word accuracy. Unlike the DocBank
paper's area-based metric, every word has equal weight; scores are not directly
comparable. CORD retains strict BIO entity F1.
Programmatic DocBank Trainer calls must supply a word-level `metric_fn`; missing
adapters raise instead of silently applying BIO scoring.

Loading prints pages with windows, window counts and loading seconds. `--limit`
caps pages per split; `--overfit_n` selects windows. Limited run directories have
`_limit<N>` after any overfit suffix, keeping smoke runs separate from full runs.
The native loader holds all windows in memory; startup is repeated on resume.
Profile sample counts and throughput refer to windows, not pages.

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m docvision.training.train_tagger --config configs\docbank.yaml --seed 13 --device cuda --output_dir checkpoints --override precision=bf16 gradient_checkpointing=true
```

| Run id | Train / val pages | Train / val windows | s / optimizer step | Eval time (s) | Peak GPU memory | Best val macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| `docbank_seed13` | 9,994 / 1,000 | 37,080 / 5,131 | 0.232 | 52 | 2.36 GiB | 0.8111 (step 3000) |
| `docbank_2ep/docbank_seed13` | 9,994 / 1,000 | 37,080 / 5,131 | 0.247 | 53 | 2.36 GiB | 0.8174 (step 4635) |

Measured on 4 Dec 2026 with code `3ec3fe2`:

- Six of the 10,000 training pages have no words, so 9,994 pages give windows.
  One epoch is 4,635 optimizer steps; the 3000-step budget covers 0.65 epoch.
- The run used the whole budget and did not stop early. Validation macro F1 rose
  at every evaluation (0.281, 0.553, 0.577, 0.735, 0.797 and 0.811 at steps
  500 to 3000); the longer run below tests whether more steps help.
- Fit wall time 17.2 min. Loading and windowing take about 1 min more before
  training (train 48 s, validation 8 s) and are repeated on resume.
- Best checkpoint (step 3000): macro F1 0.8111, micro F1 (word accuracy) 0.9644.
  Per class: figure 1.000, paragraph 0.980, abstract 0.951, reference 0.949,
  section 0.942, caption 0.930, title 0.862, equation 0.860, table 0.823,
  author 0.796, footer 0.770, list 0.683, date 0.000.
- `date` has only 57 of the 884,176 validation words and is never predicted.
  Because every class has weight 1/13, macro F1 over the other 12 classes is
  0.879.
- Overfit sanity check (`docbank_seed13_overfit16_limit20`: 16 windows from 20
  pages, batch 2, no accumulation, 400 steps): loss 2.59 -> 0.001, micro F1
  0.9993. The 16 windows contain 4 classes; equation, list and paragraph reach
  F1 1.0, while section (2 words) is never predicted, so macro F1 stays at
  0.2307.
- Smoke run (`docbank_seed13_limit20`, 20 pages, 20 steps): pipeline check only.
- Reloading `best/` with `load_tagger` and predicting validation in fp32
  reproduces macro F1 0.8111 exactly; 117 windows/s at batch 8, no window is
  truncated.

Longer run (4 Dec 2026, code `b83ad49`): the same command with
`--output_dir checkpoints\docbank_2ep --max_steps 9270` (two epochs) and
`training.save_every_steps=500`; everything else is unchanged.

- Early stopping ended it at step 6000 (1.3 epochs, 36.6 min fit wall time). The
  best checkpoint is at step 4635, the end of the first epoch: macro F1 0.8174,
  micro F1 0.9642, and 0.886 macro over the 12 classes without `date`.
- Against the 3000-step run, macro F1 is 0.63 points higher but word accuracy
  is the same (0.9642 vs 0.9644). Macro F1 moves by up to 0.13 between
  consecutive evaluations (0.774, 0.660 and 0.794 at steps 2500, 3000 and 3500)
  because `author` (1,737 validation words), `title` (610) and `date` (57) are
  tiny. The gain is within this noise, so more steps do not clearly help; the
  3000-step budget is enough for this subset.
- Per class at step 4635 (change against the 3000-step run): author 0.839
  (+0.043), footer 0.829 (+0.059), title 0.873 (+0.011), list 0.655 (-0.027),
  table 0.808 (-0.015); every other class is within 0.01.
- `docbank_2ep/docbank_seed13` is the DocBank result we report, because it has
  the highest validation macro F1. Both runs use seed 13 only.
- Reloading its `best/` reproduces macro F1 0.8174 exactly; 111 windows/s at
  batch 8, no window is truncated.

## Final status (17 Dec 2026)

Every user#2 run is finished; no GPU work is left on this side. Fit wall times
are measured (`profile.json`) and exclude data loading:

| Experiment | Runs | Status | Fit wall time |
| --- | --- | --- | --- |
| M1 LayoutLMv3 on CORD (3 seeds) | 3 | done | 51.9 min (seed 2024: resumed segment only) |
| B2 XLM-R text-only on CORD (3 seeds) | 3 | done | 29.7 min |
| M2 LiLT on CORD (3 seeds) | 3 | done | 30.5 min |
| M1 on DocBank (3000-step budget, then two-epoch budget with early stopping) | 2 | done | 53.8 min |
| Overfit sanity checks and DocBank smoke run | 5 | done | 17.0 min |
| **Total** | **16** | | **183 min (about 3.0 h)** |

Peak GPU memory never exceeded 5.17 GiB (B2), so every run fits a much smaller
GPU than the 16 GB card used here.

Run logs (`metrics.jsonl`, `profile.json`, `config.yaml`) of all 16 runs are in
`runs/u2/`. `runs/b2_validation.json`, `runs/m1_validation.json` and
`runs/m2_validation.json` re-score each best checkpoint with
`evaluation/metrics.field_scores` (micro and per-field F1, exact match); the
micro F1 equals the logged `val_f1` of every run.

The M1 ablations (no layout, no image, frozen lower layers; 3 seeds each) belong
to user#4 and are reported in `runs/results.md`. They reuse the M1 command above
with one override and their own output folder, so they do not overwrite the M1
runs, for example:

```powershell
.venv\Scripts\python.exe -m docvision.training.train_tagger --config configs\layoutlmv3.yaml --seed 13 --device cuda --output_dir checkpoints\ablation_no_image --override precision=bf16 gradient_checkpointing=true training.batch_size=2 training.grad_accum_steps=4 training.eval_every_steps=100 training.save_every_steps=100 ablation.use_image=false
```

The other two variants use `ablation.use_layout=false` and
`ablation.freeze_lower_layers=<number of frozen encoder layers>`. At 14-20 min
per run, the nine runs need 2-3 h on this GPU.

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
