"""Runs the real trainer on a tiny random LiLT model; no download is needed."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_models_smoke import make_tagger  # noqa: F401  (pytest fixture)

from docvision.data.schema import LABELS
from docvision.feedback.finetune import finetune


@pytest.mark.parametrize("make_tagger", ["lilt"], indirect=True)
def test_lilt_checkpoint_trains_for_the_requested_steps(
    make_tagger,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    checkpoint = tmp_path / "tagger"
    tagger = make_tagger(labels=LABELS)
    tagger.config["training"] = {"lr": 1e-3}  # real checkpoints store the full recipe
    tagger.save_pretrained(checkpoint)
    record = {
        "prediction": {
            "ocr": {
                "words": ["tea", "4.O0"],
                "boxes": [[0, 0, 100, 20], [800, 0, 900, 20]],
            }
        },
        "correction": {
            "menu": [
                {
                    "name": {"text": "tea", "token_indices": [0]},
                    "price": {"text": "4.00", "token_indices": [1]},
                }
            ]
        },
    }
    feedback_path = tmp_path / "corrections.jsonl"
    feedback_path.write_text((json.dumps(record) + "\n") * 3, encoding="utf-8")

    result = finetune(
        feedback_path=feedback_path,
        checkpoint_dir=checkpoint,
        output_dir=tmp_path / "retrained",
        max_steps=5,
        dry_run=False,
    )

    assert result["status"] == "complete"
    assert result["steps"] == 5
    assert (tmp_path / "retrained" / "last" / "config.yaml").is_file()
