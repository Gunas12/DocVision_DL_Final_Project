# Compute measurements

Run downloads, training and GPU checks manually. No hardware performance results
are supplied here. The user-reported target is Windows 11, RTX 5070 Ti (16 GB,
compute capability 12.0), and Torch 2.15.0+cu132. Record actual profile values.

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

Record the seed, command, batch size, accumulation, max length and checkpointing
switch alongside these fields. Profiling covers the current fit invocation,
excluding initial dataset/model loading. Epoch entries with `complete: false`
are partial segments and must not be reported as full-epoch timings.
An already-finished resume preserves the previous useful profile.

Validation values are the `val_f1` fields of `kind: eval` records in metrics.jsonl.
Overfit runs evaluate the same selected training documents; they are sanity checks,
not validation benchmarks. Suggested sanity targets are entity F1 >= 0.98 and
recent training loss below 0.1; these are targets, not measured results.

The shared CORD loader currently decodes images transiently to obtain dimensions
during metadata parsing. The CLI retains no such images; later batching is lazy,
and Trainer validates metadata without decoding images. Removing the initial
decode pass requires a metadata-only loader interface from user#1.
