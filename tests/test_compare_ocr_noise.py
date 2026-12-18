"""The cached comparison must agree with a full run on identical inputs."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_resume_noise_comparison(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    pytest.importorskip("torchcrf")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "src"))
    spec = importlib.util.spec_from_file_location(
        "compare_noise", root / "scripts/compare_ocr_noise.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    sample = SimpleNamespace(words=["milk"], boxes=[[0, 0, 1, 1]], labels=["B-ITEM"])
    batches = {level: [sample] for level in script.LEVELS}
    monkeypatch.setattr(script, "noisy_sets", lambda root: batches)
    scored = []

    def scorer(model, path, seed, device):
        scored.append((model, seed))
        return lambda words, boxes, image: {"labels": ["B-ITEM"]}

    monkeypatch.setattr(script, "scorer", scorer)
    reference = script.field_scores([sample.labels], [sample.labels])
    runs = tmp_path / "runs"
    runs.mkdir()
    for model, family in (("M2", "lilt"), ("B2", "text_baseline")):
        rows = []
        for seed in (13, 42, 2024):
            folder = tmp_path / "checkpoints" / f"{family}_seed{seed}" / "best"
            folder.mkdir(parents=True)
            weights = f"{family}-{seed}".encode()
            (folder / "model.safetensors").write_bytes(weights)
            rows.append(
                {
                    "seed": seed,
                    "validation": reference,
                    "best_checkpoint_sha256": hashlib.sha256(weights).hexdigest(),
                }
            )
        (runs / f"{model.lower()}_validation.json").write_text(
            json.dumps({"runs": rows})
        )

    def run(*flags):
        monkeypatch.setattr(sys, "argv", ["compare_ocr_noise.py", *flags])
        script.main()

    run("--lilt-only")
    assert scored == [("M2", s) for s in (13, 42, 2024)]
    cache = str(runs / "lilt_robustness.json")
    scored.clear()
    run("--lilt-results", cache)
    assert scored == [("B2", s) for s in (13, 42, 2024)]
    result = runs / "tagger_robustness.json"
    resumed = json.loads(result.read_text())
    run()
    full = json.loads(result.read_text())

    assert resumed == full
    sample.words = ["changed"]
    with pytest.raises(SystemExit):
        run("--lilt-results", cache)
