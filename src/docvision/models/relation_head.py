"""Binary logistic head on frozen span vectors and relative geometry."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=4)
def _weights_id(files):
    digest = hashlib.sha256()
    for name, _modified, _size in files:
        with open(name, "rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def weights_id(tagger_dir):
    """Identify a tagger by the content of its weight files."""
    files = sorted(Path(tagger_dir).glob("*.safetensors")) or [
        Path(tagger_dir) / "pytorch_model.bin"
    ]
    return _weights_id(tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files))


class RelationHead:
    def __init__(self, width, seed=13):
        self.weights = (
            np.random.default_rng(seed).normal(0, 0.01, 2 * width + 8).astype("float32")
        )
        self.bias = 0.0
        self.threshold = 0.5
        self.tagger = ""  # weights_id of the tagger whose hidden states it was trained on

    def features(self, spans, hidden, pairs):
        vectors = np.asarray(hidden, dtype="float32")
        if vectors.ndim != 2 or 2 * vectors.shape[1] + 8 != len(self.weights):
            raise ValueError(
                "Relation head needs aligned hidden states from its training tagger"
            )
        if not pairs:
            return np.empty((0, len(self.weights)), dtype="float32")
        h = np.stack([vectors[s.field.token_indices].mean(axis=0) for s in spans])
        boxes = np.array([s.field.box for s in spans], dtype="float32")
        left, right = np.array(pairs).T
        delta = (boxes[right] - boxes[left]) / 1000
        return np.column_stack((h[left], h[right], delta, abs(delta)))

    def probabilities(self, x):
        return 1 / (1 + np.exp(-np.clip(x @ self.weights + self.bias, -60, 60)))

    def score(self, spans, hidden, pairs):
        return self.probabilities(self.features(spans, hidden, pairs))

    def step(self, x, y, lr):
        residual = self.probabilities(x) - y
        self.weights -= lr * (x.T @ residual) / len(y)
        self.bias -= lr * float(residual.mean())

    def save(self, path):
        path = Path(path)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            weights=self.weights,
            bias=self.bias,
            threshold=self.threshold,
            tagger=self.tagger,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            head = cls((len(data["weights"]) - 8) // 2)
            head.weights = data["weights"].copy()
            head.bias = float(data["bias"])
            head.threshold = float(data["threshold"])
            head.tagger = str(data["tagger"]) if "tagger" in data else ""
        return head


@lru_cache(maxsize=4)
def load_head(path):
    return RelationHead.load(path)
