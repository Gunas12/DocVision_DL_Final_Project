# Reproduce the B1 validation result

From the repository root, run `bash scripts/reproduce.sh b1` for B1 alone. The full `make reproduce` target also checks LiLT. The shell script uses the repository's .venv Python when present; set PYTHON to select another interpreter. The reproduction ran on Linux x86_64 CPU with Python 3.12.16, PyTorch 2.6.0+cpu, pytorch-crf 0.7.2, datasets 5.2.0, PyArrow 26.0.1 and MLflow tracking client 3.18.0.

The command uses prepared CORD data if available. On a fresh checkout it fetches just the ground-truth columns for train and validation from a pinned CORD v2 revision. The trainer checks each annotation against the frozen manifest. It performs ten fresh epochs per seed and writes checkpoints and a comparison.json to a unique directory under checkpoints/. Each run checks the selected checkpoint's field F1 and receipt-level exact match against runs/b1_validation.json (absolute tolerance 1e-9). A mismatch exits with status 1 and retains the comparisons. Different platforms or library versions can yield different numerical results.

## Verification run

Trained against main at ef43a06 using 800 training and 100 validation receipts. No test receipts were accessed. Run IDs refer to the verification environment's local MLflow store.

| Seed | Best epoch | Field F1 | Receipt exact match | MLflow run ID |
|---|---:|---:|---:|---|
| 13 | 10 | 0.921264 | 0.65 | 560f3df5f6c048809a14dd12b8fa01ee |
| 42 | 10 | 0.923494 | 0.65 | 5e42baf8a12140e7bbd857b9b3bc9b1c |
| 2024 | 8 | 0.899395 | 0.65 | 3f91bef657194cb9a17b6f89faf2659e |

All six values matched the reference. Mean field F1 was 0.914718. Elapsed wall time for this run, including annotation retrieval, was 62.4 seconds.
