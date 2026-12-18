# Warm CPU field-tagging latency

| Model | p50 (ms) | p95 (ms) | Worker peak RSS (MiB) |
|---|---:|---:|---:|
| B0 | 0.046 | 0.117 | 18.2 |
| B1 | 0.611 | 1.229 | 213.3 |

Measured on Linux x86_64, AMD EPYC 9V45, Python 3.12.16. Each model ran in a fresh process. Ten warm-up calls preceded five shuffled passes over the same 100 CORD validation receipts, one receipt per call. Percentiles pool the 500 measured calls. B1 used the published seed-13 checkpoint, PyTorch 2.6.0+cpu and one PyTorch CPU thread.

The timer starts with receipt words and boxes already available and ends when the predicted BIO tags are available. B0 includes row grouping and rules. B1 includes vocabulary lookup, tensor creation, the BiLSTM and CRF decoding. Loading, OCR, relation extraction, validation rules and HTTP/UI overhead are outside the interval. RSS is a worker-process high-water mark including imports, model loading and input records. B1 has 226,402 learned parameters and its serialized best checkpoint occupies 956,982 bytes. B0 uses no learned weights.

From the repository root, run `python scripts/benchmark_latency.py` with prepared CORD data and the published B1 checkpoint. Use `--output` to keep an additional measurement. The optional `--device cuda` selects CUDA for B1 when available. This report contains CPU measurements only.
