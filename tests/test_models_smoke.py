"""Offline model checks; pretrained weights are explicitly opt-in."""
import json
import os
import random
from pathlib import Path
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import numpy as np
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
    LayoutLMv3Config,
    LayoutLMv3ForTokenClassification,
    LayoutLMv3ImageProcessor,
    LayoutLMv3Processor,
    LayoutLMv3TokenizerFast,
    LiltConfig,
    LiltForTokenClassification,
    PreTrainedTokenizerFast,
    XLMRobertaConfig,
    XLMRobertaForTokenClassification,
)

from docvision.data import dataset as dataset_module
from docvision.data.cord import CordSample
from docvision.data.dataset import CordDataset, DocBankDataset, count_word_tokens
from docvision.data.docbank import DOCBANK_LABELS, DocBankSample
from docvision.data.schema import ID2LABEL, LABELS
from docvision.models.layoutlmv3_tagger import (
    LayoutLMv3Tagger,
    load_config,
    load_tagger,
    validate_boxes,
)
from docvision.models.lilt_tagger import LiltTagger
from docvision.models.text_baseline import TextBaselineTagger
from docvision.training import train_tagger as cli
from docvision.training import trainer as trainer_module
from docvision.training.trainer import Trainer, resolve_precision


@pytest.fixture
def make_tagger(request):
    def make(*, labels=None, gradient_checkpointing=True, **ablation):
        labels = ["O", "B-item", "I-item"] if labels is None else labels
        torch.manual_seed(13)
        torch.set_num_threads(2)
        vocab = {word: i for i, word in enumerate(
            ["<s>", "<pad>", "</s>", "<unk>", "Ġ", "t", "e", "a", "p", "o", "Ġt", "Ġte", "Ġtea", "po", "pot"]
        )}
        backend = Tokenizer(BPE(vocab, [("Ġ", "t"), ("Ġt", "e"), ("Ġte", "a"), ("p", "o"), ("po", "t")]))
        backend.pre_tokenizer = ByteLevel(add_prefix_space=True)
        processor = LayoutLMv3Processor(LayoutLMv3ImageProcessor(apply_ocr=False),
                                       LayoutLMv3TokenizerFast(tokenizer_object=backend))
        config = {"model": {"name": "layoutlmv3", "pretrained": "offline"}, "max_length": 8,
                  "image_size": 16, "ablation": ablation, "gradient_checkpointing": gradient_checkpointing}
        if getattr(request, "param", "layoutlmv3") == "lilt":
            config["model"]["name"] = "lilt"
            model = LiltForTokenClassification(LiltConfig(
                vocab_size=len(vocab), hidden_size=24, num_hidden_layers=2, num_attention_heads=2,
                intermediate_size=32, max_position_embeddings=16, pad_token_id=1, num_labels=len(labels),
            ))
            return LiltTagger(config, labels, model=model, tokenizer=processor.tokenizer)
        if getattr(request, "param", "layoutlmv3") == "text_baseline":
            config["model"]["name"] = "text_baseline"
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=processor.tokenizer.backend_tokenizer,
                                               bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
            model = XLMRobertaForTokenClassification(XLMRobertaConfig(
                vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2,
                num_attention_heads=2, intermediate_size=37, max_position_embeddings=16, num_labels=len(labels),
            ))
            return TextBaselineTagger(config, labels, model=model, tokenizer=tokenizer)
        model = LayoutLMv3ForTokenClassification(LayoutLMv3Config(
            vocab_size=len(vocab), hidden_size=32, coordinate_size=4, shape_size=8,
            num_hidden_layers=2, num_attention_heads=2, intermediate_size=37,
            max_position_embeddings=16, input_size=16, patch_size=8, num_labels=len(labels),
            visual_embed=ablation.get("use_image", True),
        ))
        return LayoutLMv3Tagger(config, labels, model=model, processor=processor)
    return make


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "lilt"], indirect=True)
def test_checkpointing_api_selection(make_tagger, monkeypatch, modern):
    tagger = make_tagger(gradient_checkpointing=False)
    calls = []
    if modern:
        monkeypatch.setattr(tagger.model, "activation_checkpointing_enable", lambda **kwargs: calls.append(kwargs))
        argument = "activation_checkpointing_kwargs"
    else:
        monkeypatch.setattr(tagger.model, "activation_checkpointing_enable", None)
        monkeypatch.setattr(tagger.model, "gradient_checkpointing_enable", lambda **kwargs: calls.append(kwargs))
        argument = "gradient_checkpointing_kwargs"
    config = {**tagger.config, "gradient_checkpointing": True}
    assets = {"processor": tagger.processor} if hasattr(tagger, "processor") else {"tokenizer": tagger.tokenizer}
    type(tagger)(config, model=tagger.model, **assets)
    assert calls == [{argument: {"use_reentrant": False}}]


@pytest.mark.parametrize("ablation", [{}, {"use_layout": False}, {"use_image": False}, {"freeze_lower_layers": 1}])
def test_forward_alignment_and_ablations(make_tagger, ablation):
    reference_tagger = make_tagger(gradient_checkpointing=False, **ablation)
    tagger = make_tagger(**ablation)
    encoder = tagger.model.layoutlmv3.encoder
    assert encoder.gradient_checkpointing
    assert all(layer.gradient_checkpointing for layer in encoder.layer)
    assert all(layer._gradient_checkpointing_func.keywords["use_reentrant"] is False for layer in encoder.layer)
    assert not reference_tagger.model.layoutlmv3.encoder.gradient_checkpointing
    inputs = tagger.encode(["teapot", "tea"], [[-5, 0, 1200, 20], [0, 0, 3, 4]], word_labels=["B-item", "O"])
    assert inputs["labels"].tolist() == [[-100, 1, -100, 0, -100, -100, -100, -100]]
    assert ("pixel_values" in inputs) == tagger.use_image
    if not tagger.use_layout:
        assert inputs["bbox"].count_nonzero() == 0
    rng = torch.get_rng_state()
    reference = reference_tagger(**inputs)
    reference.loss.backward()
    torch.set_rng_state(rng)
    output = tagger(**inputs)
    assert output.logits.shape == (1, 8, 3) and torch.isfinite(output.loss)
    output.loss.backward()
    torch.testing.assert_close(output.loss, reference.loss)
    reference_parameters = dict(reference_tagger.named_parameters())
    for name, parameter in tagger.named_parameters():
        torch.testing.assert_close(parameter.grad, reference_parameters[name].grad)
    assert tagger.model.classifier.weight.grad is not None
    if ablation.get("freeze_lower_layers"):
        for name, parameter in tagger.model.layoutlmv3.named_parameters():
            if not name.startswith("encoder.") or name.startswith("encoder.layer.0."):
                assert not parameter.requires_grad and parameter.grad is None
        assert any(p.requires_grad for p in tagger.model.layoutlmv3.encoder.layer[1].parameters())


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
@pytest.mark.parametrize("api", ["predict", "predict_batch"])
@pytest.mark.parametrize("fail", [False, True])
def test_prediction_restores_modes(make_tagger, training, api, fail):
    tagger = make_tagger().train(training)
    tagger.model.dropout.eval()  # Preserve intentional mixed submodule modes too.
    modes = {name: module.training for name, module in tagger.named_modules()}
    observed = []

    def inspect_mode(module, args):
        assert torch.is_inference_mode_enabled()
        assert all(not child.training for child in tagger.modules())
        observed.append(True)
        if fail:
            raise RuntimeError("inference failed")

    doc = {"words": ["tea"], "boxes": [[0, 0, 10, 10]]}
    handle = tagger.model.register_forward_pre_hook(inspect_mode)
    try:
        kwargs = doc if api == "predict" else {"docs": [doc]}
        if fail:
            with pytest.raises(RuntimeError, match="inference failed"):
                getattr(tagger, api)(**kwargs)
        else:
            getattr(tagger, api)(**kwargs)
        assert observed == [True]
    finally:
        handle.remove()
    assert tagger.predict_batch([]) == []
    assert modes == {name: module.training for name, module in tagger.named_modules()}


@pytest.mark.parametrize("labels, fallback", [(["B-item", "O", "I-item"], "O"), (["B-item", "I-item"], "B-item")])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
@pytest.mark.parametrize("use_image", [False, True])
def test_truncated_words_use_outside_label(make_tagger, labels, fallback, use_image):
    tagger = make_tagger(labels=labels, use_image=use_image)
    result = tagger.predict(["teapot"] * 9, [[0, 0, 10, 10]] * 9, return_hidden=True)
    assert result["truncated"] and result["labels"][3:] == [fallback] * 6
    assert all(prob > 0 for prob in result["probs"][:3])
    assert result["probs"][3:] == [0.0] * 6
    assert np.all(result["label_probs"][3:] == 0) and np.all(result["hidden"][3:] == 0)


@pytest.mark.parametrize("use_image", [False, True])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
def test_inference_pads_to_batch_longest(make_tagger, use_image):
    tagger = make_tagger(use_image=use_image).eval()
    docs = [{"words": words, "boxes": [[0, 0, 10, 10]] * len(words)}
            for words in (["tea"], ["teapot", "tea"])]
    lengths = []
    handle = tagger.model.register_forward_pre_hook(
        lambda module, args, kwargs: lengths.append(kwargs["input_ids"].shape[1]), with_kwargs=True,
    )
    try:
        single = tagger.predict(**docs[0])
        batched = tagger.predict_batch(docs, batch_size=2)
    finally:
        handle.remove()
    assert lengths == [3, 5] and max(lengths) < tagger.config["max_length"]
    for doc, result in zip(docs, batched):
        padded = tagger.encode(**doc)
        assert padded["input_ids"].shape[1] == tagger.config["max_length"]
        with torch.inference_mode():
            probabilities = tagger(**padded).logits.softmax(-1)[0].numpy()
        first = [i for i, word in enumerate(padded.word_ids())
                 if word is not None and (i == 0 or padded.word_ids()[i - 1] != word)]
        np.testing.assert_allclose(result["label_probs"], probabilities[first], atol=1e-4)
    np.testing.assert_allclose(single["label_probs"], batched[0]["label_probs"], atol=1e-4)


@pytest.mark.parametrize("use_image", [False, True])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
def test_predict_batch_hidden_truncation_and_reload(make_tagger, tmp_path, use_image):
    tagger = make_tagger(use_image=use_image).eval()
    docs = [{"words": words, "boxes": [[0, 0, 10, 10]] * len(words)}
            for words in (["teapot", "tea"], ["teapot"] * 9, [], ["tea"] * 5 + ["teapot"])]
    results = tagger.predict_batch(docs, batch_size=2, return_hidden=True)
    for doc, result in zip(docs, results):
        assert len(result["labels"]) == len(result["probs"]) == len(doc["words"])
        assert result["label_probs"].shape == (len(doc["words"]), 3)
        assert result["hidden"].shape == (len(doc["words"]), tagger.model.config.hidden_size)
        assert result["label_probs"].dtype == result["hidden"].dtype == np.float32
    assert [r["truncated"] for r in results] == [False, True, False, True]
    assert np.all(results[1]["label_probs"][3:] == 0) and np.all(results[1]["hidden"][3:] == 0)
    encoded = tagger.encode(**docs[0])
    with torch.inference_mode():
        output = tagger(**encoded, output_hidden_states=True)
    np.testing.assert_allclose(results[0]["hidden"], output.hidden_states[-1][0, [1, 3]].numpy(), atol=1e-6)
    assert not tagger.training and not tagger.model.training
    tagger.save_pretrained(tmp_path)
    loaded = load_tagger(tmp_path)
    assert loaded.id2label == tagger.id2label
    prediction = loaded.predict(**docs[0])
    np.testing.assert_allclose(prediction["label_probs"], results[0]["label_probs"], atol=1e-6)
    assert "hidden" not in prediction
    with pytest.raises(ValueError, match="test split"):
        tagger.predict_batch([{**docs[0], "split": "test"}])
    with pytest.raises(ValueError, match="batch_size"):
        tagger.predict_batch(docs, batch_size=0)


@pytest.mark.parametrize("boxes", [
    [], [None], [4], [[0, 0, 1]], [[0, 0, 1, 2, 3]],
    [[2, 0, 1, 3]], [[0, 4, 1, 3]], [[1.49, 0, 1.4, 2]], [[1001.2, 0, 1000.8, 2]],
    [[0, 0, float("nan"), 2]], [[0, -float("inf"), 1, 2]], [[0, 0, np.float32("inf"), 2]],
    [[0, 0, "1", 2]], [[0, 0, True, 2]], [[0, 0, 1 + 2j, 2]],
])
def test_invalid_boxes(boxes):
    with pytest.raises(ValueError):
        validate_boxes(["tea"], boxes)


@pytest.mark.parametrize("box, expected", [
    ([0.0, 0.0, 1.5, 2.5], [0, 0, 2, 2]),
    ([-10.6, -0.49, 1001.3, 2.51], [0, 0, 1000, 3]),
    ([np.int64(-3), np.float32(1.6), np.float64(2.5), np.int32(4)], [0, 2, 2, 4]),
])
def test_real_boxes_round_and_encode(make_tagger, box, expected):
    assert validate_boxes(["tea"], [box]) == [expected]
    encoded = make_tagger(use_image=False).encode(["tea"], [box])
    assert encoded["bbox"].dtype == torch.long
    assert encoded["bbox"][0, 1].tolist() == expected


def test_config_and_box_clipping(tmp_path):
    config = load_config("configs/layoutlmv3.yaml", ["training.lr=3e-5", "ablation.use_image=false"])
    assert config["training"]["lr"] == 3e-5 and config["training"]["batch_size"] == 2
    assert load_config("configs/text_baseline.yaml")["training"] == load_config("configs/layoutlmv3.yaml")["training"]
    assert load_config("configs/lilt.yaml")["training"] == load_config("configs/layoutlmv3.yaml")["training"]
    assert not config["ablation"]["use_image"] and config["ablation"]["use_layout"]
    with pytest.raises(ValueError, match="test split"):
        load_config("configs/layoutlmv3.yaml", ["data.split=test"])
    assert validate_boxes(["tea"], [[-10, -20, 1100, 1200]]) == [[0, 0, 1000, 1000]]
    parent, child = tmp_path / "parent.yaml", tmp_path / "child.yaml"
    parent.write_text("labels: [O, B-item]\ntraining: {lr: 0.01, batch_size: 4}\n", encoding="utf-8")
    child.write_text("inherit: parent.yaml\nlabels: [O]\ntraining: {lr: 0.02}\n", encoding="utf-8")
    assert load_config(child) == {"labels": ["O"], "training": {"lr": 0.02, "batch_size": 4}}
    parent.write_text("inherit: child.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_config(child)


@pytest.mark.skipif(os.getenv("RUN_SLOW") != "1", reason="Set RUN_SLOW=1 to download pretrained weights")
def test_pretrained_layoutlmv3_forward():
    tagger = LayoutLMv3Tagger(load_config("configs/layoutlmv3.yaml"), ["O", "B-item"])
    inputs = tagger.encode(["tea", "milk", "tax", "total", "5"], [[0, 0, 10, 10]] * 5)
    with torch.inference_mode():
        assert tagger(**inputs).logits.shape == (1, 512, 2)


@pytest.fixture
def training_case(make_tagger, tmp_path):
    records = [{"words": words, "boxes": [[0, 0, 10, 10]] * len(words),
                "labels": ["B-item"] + ["I-item"] * (len(words) - 1)}
               for words in (["tea"], ["teapot", "tea"], ["tea", "teapot"], ["teapot"])]

    def make(name="run", *, use_image=False, use_layout=True, tracker=None, metric_fn=None, seed=13, overwrite=False, **options):
        training = {"batch_size": 1, "grad_accum_steps": 1, "lr": 0.01, "weight_decay": 0.01,
                    "warmup_ratio": 0.25, "max_epochs": 2, "max_steps": None,
                    "early_stopping_patience": 20, "eval_every_steps": 3, "save_every_steps": 1, **options}
        config = {"seed": seed, "precision": "bf16", "output_dir": str(tmp_path / name), "training": training}
        return Trainer(make_tagger(use_image=use_image, use_layout=use_layout), records, records, config,
                       tracker=tracker, metric_fn=metric_fn, overwrite=overwrite)
    return make


@pytest.mark.parametrize("device, requested, capability, expected", [
    ("cpu", "bf16", 0, "fp32"), ("cpu", "fp16", 0, "fp32"), ("cpu", "fp32", 0, "fp32"),
    ("cuda", "bf16", 7, "fp16"), ("cuda", "bf16", 8, "bf16"), ("cuda", "fp16", 7, "fp16"),
])
def test_precision_policy(monkeypatch, caplog, device, requested, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (capability, 0))
    assert resolve_precision(device, requested) == expected
    assert ("falling back" in caplog.text) == (device == "cuda" and requested == "bf16" and capability < 8)
    with pytest.raises(ValueError):
        resolve_precision(device, "invalid")


@pytest.mark.parametrize("use_image", [False, True])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
def test_training_collate_and_update(training_case, use_image, monkeypatch):
    trainer = training_case(use_image=use_image)
    inputs = trainer.collate(trainer.train_records[:2])
    assert inputs["input_ids"].shape == (2, 5)
    assert inputs["labels"][0, 3:].tolist() == [-100, -100]
    if "bbox" in inputs:
        assert inputs["bbox"][0, 3:].count_nonzero() == 0
    assert ("pixel_values" in inputs) == trainer.tagger.use_image
    assert trainer.precision == "fp32" and trainer.scaler is None
    clip = Mock(wraps=torch.nn.utils.clip_grad_norm_)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    assert len(trainer.fit(stop_after=1)) == 1 and clip.call_args.args[1] == 1.0
    assert trainer.scheduler.last_epoch == 1 and trainer.scheduler.get_last_lr()[0] == 0.005


@pytest.mark.parametrize("accumulation", [1, 2, 3])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
def test_resume_reproduces_losses_and_rng(training_case, accumulation):
    full = training_case("full", grad_accum_steps=accumulation)
    losses = full.fit()
    assert len(losses) == ((4 + accumulation - 1) // accumulation) * 2
    assert np.mean(losses[-2:]) < np.mean(losses[:2]) and full.scheduler.get_last_lr() == [0.0]
    rng = (random.random(), np.random.rand(), torch.rand(2))
    partial = training_case("resume", grad_accum_steps=accumulation)
    partial.fit(stop_after=1)
    assert partial.state["step_in_epoch"] == accumulation
    resumed = training_case("resume", grad_accum_steps=accumulation, overwrite=accumulation == 2)
    assert resumed.fit(resume="auto") == losses
    assert resumed.state == full.state and resumed.scheduler.state_dict() == full.scheduler.state_dict()
    for actual, expected in zip(resumed.tagger.parameters(), full.tagger.parameters()):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert (random.random(), np.random.rand()) == rng[:2]
    torch.testing.assert_close(torch.rand(2), rng[2], atol=0, rtol=0)
    state = torch.load(resumed.run_dir / "last/trainer_state.pt", weights_only=False)
    assert {"optimizer", "scheduler", "scaler", "python_rng", "numpy_rng", "torch_rng", "cuda_rng"} <= state.keys()


@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
def test_early_stopping_tracking_and_init_from(training_case, tmp_path, monkeypatch):
    tracker = Mock()
    trainer = training_case(tracker=tracker, metric_fn=lambda gold, pred: 0.5,
                            eval_every_steps=1, early_stopping_patience=1)
    assert len(trainer.fit()) == 2 and trainer.state["patience_counter"] == 1
    assert tracker.log_params.call_args.args[0]["seed"] == 13
    assert tracker.log_metrics.call_count == 2
    rows = [json.loads(line) for line in (trainer.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["config"] and rows[0]["git_commit"] and rows[-1]["val_f1"] == 0.5
    checkpoint = trainer.run_dir / "best"
    assert all((checkpoint / name).is_file() for name in ("labels.json", "config.yaml", "trainer_state.pt", "tokenizer_config.json"))
    fresh = Trainer(None, trainer.train_records, trainer.val_records,
                    {"output_dir": str(tmp_path / "fresh")}, init_from=checkpoint)
    assert not fresh.optimizer.state and fresh.state["global_step"] == 0
    for actual, expected in zip(fresh.tagger.parameters(), load_tagger(checkpoint).parameters()):
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="mutually exclusive"):
        fresh.fit(resume="auto")
    trainer.metric_fn = None
    monkeypatch.setattr(trainer.tagger, "predict_batch", lambda records, **kwargs:
                        [{"labels": ["O"]}] + [{"labels": r["labels"]} for r in records[1:]])
    assert trainer.evaluate() == pytest.approx(6 / 7)  # Three correct entities, one missed.


def test_checkpoint_failure_recovery_and_split_guards(training_case, monkeypatch):
    trainer = training_case()
    trainer.fit(stop_after=1)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", Mock(side_effect=OSError("interrupted write")))
        with pytest.raises(OSError, match="interrupted write"):
            trainer.save_checkpoint()
    last = trainer.run_dir / "last"
    assert (last / "trainer_state.pt").is_file()
    with (trainer.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"kind": "train", "global_step": 999}\n')  # Unsaved work before a crash.
    last.replace(trainer.run_dir / ".last.previous")  # Simulate a killed publication swap.
    restored = training_case()
    restored.resume()
    assert restored.state == trainer.state and last.is_dir()
    assert all(json.loads(line)["global_step"] != 999
               for line in (trainer.run_dir / "metrics.jsonl").read_text().splitlines())
    bad = [{**trainer.train_records[0], "split": "test"}]
    held_out = type("HeldOut", (list,), {"split": "test"})(trainer.train_records)
    for action in (lambda: trainer.collate(bad), lambda: trainer.evaluate(bad),
                   lambda: trainer.evaluate(split="test"), lambda: trainer.evaluate(held_out),
                   lambda: trainer.collate(held_out),
                   lambda: Trainer(trainer.tagger, bad, bad, trainer.config)):
        with pytest.raises(ValueError, match="test split"):
            action()


@pytest.mark.parametrize("artifact", ["last", "best", "metrics.jsonl"])
def test_fresh_run_refuses_each_existing_artifact(training_case, artifact):
    trainer = training_case()
    path = trainer.run_dir / artifact
    path.write_text("existing log", encoding="utf-8") if artifact.endswith("jsonl") else path.mkdir()
    with pytest.raises(FileExistsError, match="resume.*overwrite=True"):
        trainer.fit(stop_after=1)
    assert path.exists()
    if artifact.endswith("jsonl"):
        assert path.read_text(encoding="utf-8") == "existing log"
    else:
        assert not (trainer.run_dir / "metrics.jsonl").exists()


def test_fresh_seed_preserves_prior_run_and_overwrite_replaces_it(training_case, tmp_path):
    original = training_case(eval_every_steps=1)
    original.fit(stop_after=1)
    snapshot = {p.relative_to(original.run_dir): p.read_bytes() for p in original.run_dir.rglob("*") if p.is_file()}
    fresh = training_case(seed=42, eval_every_steps=1)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        fresh.fit(stop_after=1)
    assert snapshot == {p.relative_to(fresh.run_dir): p.read_bytes() for p in fresh.run_dir.rglob("*") if p.is_file()}
    (fresh.run_dir / "old-only.txt").write_text("old artifact", encoding="utf-8")
    sibling = tmp_path / "outside.txt"
    sibling.write_text("keep", encoding="utf-8")
    replacement = training_case(seed=42, overwrite=True, eval_every_steps=1)
    replacement.fit(stop_after=1)
    replacement.fit(stop_after=2)  # Continuing the same Trainer must not clear its run.
    rows = [json.loads(line) for line in (replacement.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [row["seed"] for row in rows if row["kind"] == "run"] == [42]
    assert replacement.state["global_step"] == 2 and not (replacement.run_dir / "old-only.txt").exists()
    assert sibling.read_text(encoding="utf-8") == "keep"
    assert load_tagger(replacement.run_dir / "best").config["seed"] == 42


def test_best_is_lightweight_and_last_retains_resume_state(training_case, monkeypatch):
    trainer = training_case(eval_every_steps=1)
    trainer.fit(stop_after=1)
    best = trainer.run_dir / "best"
    best_state = torch.load(best / "trainer_state.pt", weights_only=False)
    assert best_state == {key: trainer.state[key] for key in ("best_metric", "global_step", "epoch")}
    last_state = torch.load(trainer.run_dir / "last/trainer_state.pt", weights_only=False)
    assert last_state["optimizer"]["state"] and last_state["losses"] == trainer.state["losses"]
    assert {"scheduler", "scaler", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "step_in_epoch"} <= last_state.keys()
    with monkeypatch.context() as patch:
        patch.setattr(trainer.optimizer, "state_dict", Mock(side_effect=AssertionError("optimizer serialized")))
        patch.setattr(trainer.scheduler, "state_dict", Mock(side_effect=AssertionError("scheduler serialized")))
        patch.setattr(trainer, "scaler", Mock(state_dict=Mock(side_effect=AssertionError("scaler serialized"))))
        trainer.save_checkpoint("best")
    doc = trainer.train_records[0]
    expected = trainer.tagger.predict(doc["words"], doc["boxes"])
    actual = load_tagger(best).predict(doc["words"], doc["boxes"])
    np.testing.assert_allclose(actual["label_probs"], expected["label_probs"], atol=1e-6)
    fresh = training_case("cannot-resume-best")
    with pytest.raises(ValueError, match="resume from last.*init_from"):
        fresh.fit(resume=best)
    assert fresh.state["global_step"] == 0 and not fresh.optimizer.state


@pytest.mark.parametrize("extra_leftovers", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_auto_resume_restarts_before_first_last_checkpoint(training_case, monkeypatch, caplog, extra_leftovers, overwrite):
    attempt = training_case(save_every_steps=100, eval_every_steps=100)
    log = attempt._log

    def interrupt(kind, **values):
        log(kind, **values)
        if kind == "train":
            raise RuntimeError("killed before first checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(attempt, "_log", interrupt)
        with pytest.raises(RuntimeError, match="before first checkpoint"):
            attempt.fit()
    metrics = attempt.run_dir / "metrics.jsonl"
    assert metrics.is_file() and not (attempt.run_dir / "last").exists()
    original_log = metrics.read_bytes()
    with pytest.raises(FileExistsError):
        training_case(save_every_steps=100, eval_every_steps=100).fit()
    assert metrics.read_bytes() == original_log
    leftovers = ("best", ".last.previous", ".best.previous", ".last-abandoned", ".best-abandoned")
    if extra_leftovers:
        for name in leftovers:
            directory = attempt.run_dir / name
            directory.mkdir()
            (directory / "partial").write_text("unfinished", encoding="utf-8")
    unrelated = attempt.run_dir / ".last-notes.txt"
    unrelated.write_text("keep this file", encoding="utf-8")
    unrelated_directory = attempt.run_dir / "notes"
    unrelated_directory.mkdir()
    expected = training_case("reference", save_every_steps=100, eval_every_steps=100).fit(stop_after=1)
    restarted = training_case(save_every_steps=100, eval_every_steps=100, overwrite=overwrite)
    assert restarted.state["global_step"] == 0
    assert restarted.fit(resume="auto", stop_after=1) == expected
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [(row["kind"], row["global_step"]) for row in rows] == [("run", 0), ("train", 1)]
    assert "No resumable last checkpoint" in caplog.text
    assert all(not (restarted.run_dir / name).exists() for name in leftovers)
    assert unrelated.read_text(encoding="utf-8") == "keep this file" and unrelated_directory.is_dir()


def test_schema_defaults_and_label_override(make_tagger):
    prototype = make_tagger(labels=LABELS)
    config = {**prototype.config, "labels": None}
    tagger = LayoutLMv3Tagger(config, model=prototype.model, processor=prototype.processor)
    assert tagger.id2label == ID2LABEL and tagger.config["labels"] == LABELS
    custom = make_tagger(labels=["O", "B-custom", "I-custom"])
    assert custom.config["labels"] == ["O", "B-custom", "I-custom"]


@pytest.fixture
def cli_inputs(monkeypatch, make_tagger):
    images, splits = Mock(side_effect=lambda index: Image.new("RGB", (16, 16), "white")), []

    def from_split(split, root, load_images=True):
        splits.append(split)
        samples = [CordSample(f"tiny-{split}-{i}", split, i, 16, 16, ["tea"],
                              [[0, 0, 10, 10]], ["B-ITEM_NAME"], [i]) for i in range(4)]
        return CordDataset(samples, images if load_images else None)

    def model(config, device):
        result = make_tagger(labels=config["labels"], use_image=config["ablation"]["use_image"])
        result.config.update(config)
        return result

    def trainer(*args, **kwargs):
        assert images.call_count == 0
        result = Trainer(*args, **kwargs)
        assert images.call_count == 0  # Metadata checks must not decode images.
        return result

    monkeypatch.setattr(cli.CordDataset, "from_split", from_split)
    monkeypatch.setattr(cli, "_text_cord_dataset", lambda split, root: from_split(split, root, False))
    monkeypatch.setattr(cli, "LayoutLMv3Tagger", Mock(side_effect=model))
    monkeypatch.setattr(cli, "TextBaselineTagger", Mock(side_effect=model))
    monkeypatch.setattr(cli, "LiltTagger", Mock(side_effect=model, use_image=False))
    monkeypatch.setattr(cli, "Trainer", trainer)
    return images, splits


@pytest.mark.parametrize("overfit", [None, 2])
@pytest.mark.parametrize("no_images", [False, True])
@pytest.mark.parametrize("make_tagger", ["layoutlmv3", "text_baseline", "lilt"], indirect=True)
def test_cli_cpu_step_lazy_images_and_profile(cli_inputs, tmp_path, overfit, no_images, request):
    images, splits = cli_inputs
    name = request.node.callspec.params["make_tagger"]
    args = ["--config", f"configs/{name}.yaml", "--device", "cpu", "--seed", "42", "--output_dir", str(tmp_path),
            "--max_steps", "1", "--override", "max_length=8", "image_size=16", "training.batch_size=1",
            "training.grad_accum_steps=1", "training.eval_every_steps=1", "training.save_every_steps=1"]
    if name == "lilt":
        args += ["ablation.use_image=true"]  # Capability must override an unsupported request.
    if overfit:
        args += ["--overfit_n", str(overfit)]
    if no_images:
        args += ["--no_images"]
    trainer = cli.main(args)
    suffix = f"_overfit{overfit}" if overfit else ""
    assert trainer.run_dir == tmp_path / f"{name}_seed42{suffix}"
    assert splits == (["train"] if overfit else ["train", "validation"])
    assert (trainer.train_records is trainer.val_records) == bool(overfit)
    assert trainer.state["global_step"] == 1 and (images.call_count == 0) == (no_images or name != "layoutlmv3")
    assert ("bbox" in trainer.collate([trainer.train_records[0]])) == (name != "text_baseline")
    profile_path = trainer.run_dir / "profile.json"
    profile_bytes = profile_path.read_bytes()
    profile = json.loads(profile_bytes)
    assert profile["gpu_name"] is None and profile["peak_gpu_memory_bytes"] is None
    assert profile["torch_version"] == str(torch.__version__) and profile["cuda_version"] == torch.version.cuda
    assert profile["parameter_count"] == sum(p.numel() for p in trainer.tagger.parameters())
    assert profile["optimizer_steps"] == profile["samples_seen"] == 1
    assert profile["mean_seconds_per_optimizer_step"] > 0 and profile["samples_per_second"] > 0
    assert profile["epoch_seconds"][0]["complete"] is False
    assert load_config(trainer.run_dir / "config.yaml")["labels"] == LABELS
    images.reset_mock()
    resumed = cli.main(args + ["--resume", "auto"])
    assert resumed.state["global_step"] == 1 and profile_path.read_bytes() == profile_bytes
    assert getattr(cli, {"text_baseline": "TextBaselineTagger", "layoutlmv3": "LayoutLMv3Tagger", "lilt": "LiltTagger"}[name]).call_count == 1


def test_jsonl_lazy_images_and_test_split_guards(cli_inputs, tmp_path, monkeypatch):
    path, image_path = tmp_path / "train.jsonl", tmp_path / "receipt.png"
    Image.new("RGB", (16, 16), "white").save(image_path)
    record = {"words": ["tea"], "boxes": [[0, 0, 10, 10]], "labels": ["B-ITEM_NAME"], "image_path": image_path.name}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    opened = Mock(wraps=Image.open)
    monkeypatch.setattr(Image, "open", opened)
    records = cli.jsonl_records(path, "train")
    assert opened.call_count == 0 and records.metadata[0]["group_ids"] == [-1]
    assert records[0]["image"].mode == "RGB" and opened.call_count == 1
    assert cli.jsonl_records(path, "train", use_images=False)[0]["image"] is None
    for action in (lambda: cli.cord_records("test", tmp_path), lambda: cli.jsonl_records(path, "test")):
        with pytest.raises(ValueError, match="test split"):
            action()
    assert cli_inputs[1] == []
    path.write_text(json.dumps({**record, "split": "test"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test split"):
        cli.jsonl_records(path, "train")


def test_cli_jsonl_custom_labels(cli_inputs, tmp_path):
    path = tmp_path / "custom.jsonl"
    path.write_text(json.dumps({"words": ["tea"], "boxes": [[0, 0, 10, 10]], "labels": ["B-custom"]}) + "\n", encoding="utf-8")
    trainer = cli.main(["--config", "configs/layoutlmv3.yaml", "--device", "cpu", "--no_images",
                        "--train_jsonl", str(path), "--val_jsonl", str(path), "--max_steps", "1",
                        "--output_dir", str(tmp_path), "--override", "labels=[O,B-custom,I-custom]",
                        "dataset=custom", "max_length=8", "image_size=16", "training.batch_size=1", "training.grad_accum_steps=1"])
    assert trainer.config["labels"] == ["O", "B-custom", "I-custom"] and cli_inputs[1] == []


@pytest.mark.parametrize("override", ["num_workers=1", "dataset=custom"])
def test_cli_rejects_unsupported_setup_before_loading(cli_inputs, override):
    with pytest.raises(ValueError):
        cli.main(["--config", "configs/layoutlmv3.yaml", "--override", override])
    assert cli_inputs[1] == []


def test_profile_gpu_metadata_with_mocked_cuda(training_case, monkeypatch):
    trainer = training_case()
    trainer.device = torch.device("cuda")  # Profiling only; all tensors stay on CPU.
    reset = Mock()
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "mock GPU")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 4096)
    trainer._begin_profile()
    trainer._write_profile()
    reset.assert_called_once_with(trainer.device)
    profile = json.loads((trainer.run_dir / "profile.json").read_text())
    assert profile["gpu_name"] == "mock GPU" and profile["peak_gpu_memory_bytes"] == 4096


@pytest.mark.parametrize("options, stop_after, reason", [
    ({"max_steps": 1}, None, "max_steps"), ({"max_epochs": 1}, None, "max_epochs"),
    ({"eval_every_steps": 1, "early_stopping_patience": 1}, None, "early_stopping"),
    ({}, 1, "stop_after"),
])
def test_training_completion_is_the_final_output(training_case, capsys, options, stop_after, reason):
    trainer = training_case(metric_fn=lambda gold, predicted: 0.5, **options)
    trainer.fit(stop_after=stop_after)
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith(f"training_complete: reason={reason}, global_step={trainer.state['global_step']},")
    assert "best_val_f1=" in line


@pytest.mark.parametrize("phase", ["rotate", "publish", "recover", "cleanup"])
@pytest.mark.parametrize("winerror", [5, 32])
def test_windows_checkpoint_locks_are_retried(training_case, monkeypatch, phase, winerror):
    trainer = training_case()
    trainer.fit(stop_after=1)
    checkpoint = trainer.run_dir / "last"
    previous = trainer.run_dir / ".last.previous"
    replace, remove = Path.replace, trainer_module.shutil.rmtree
    if phase == "recover":
        checkpoint.replace(previous)
    failures = []

    def busy(operation, *paths, **kwargs):
        source = Path(paths[0])
        matches = ((phase == "rotate" and source == checkpoint) or
                   (phase == "publish" and source.name.startswith(".last-")) or
                   (phase in ("recover", "cleanup") and source == previous))
        if matches and len(failures) < 2:
            failures.append(True)
            error = PermissionError("checkpoint is temporarily locked")
            error.winerror = winerror
            raise error
        return operation(*paths, **kwargs)

    monkeypatch.setattr(Path, "replace", lambda *paths: busy(replace, *paths))
    monkeypatch.setattr(trainer_module.shutil, "rmtree", lambda *paths, **kwargs: busy(remove, *paths, **kwargs))
    sleep = Mock()
    monkeypatch.setattr(trainer_module.time, "sleep", sleep)
    trainer.resume() if phase == "recover" else trainer.save_checkpoint()
    assert len(failures) == sleep.call_count == 2
    assert checkpoint.is_dir() and not previous.exists()
    restored = torch.load(checkpoint / "trainer_state.pt", weights_only=False)
    assert restored["global_step"] == 1 and restored["optimizer"]["state"]


@pytest.mark.parametrize("winerror", [5, None])
def test_failed_checkpoint_publication_restores_prior_state(training_case, monkeypatch, winerror):
    trainer = training_case()
    trainer.fit(stop_after=1)
    state_path = trainer.run_dir / "last" / "trainer_state.pt"
    prior = state_path.read_bytes()
    replace = Path.replace

    def fail(source, target):
        if source.name.startswith(".last-"):
            error = OSError("persistent publication failure")
            if winerror is not None:
                error.winerror = winerror
            raise error
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail)
    sleep = Mock()
    monkeypatch.setattr(trainer_module.time, "sleep", sleep)
    with pytest.raises(OSError, match="persistent publication failure") as caught:
        trainer.save_checkpoint()
    assert sleep.call_count == (7 if winerror is not None else 0)
    assert state_path.read_bytes() == prior and not (trainer.run_dir / ".last.previous").exists()
    if winerror is not None:
        assert "--resume auto" in caught.value.__notes__[0]


def test_text_cord_metadata_never_decodes_images(tmp_path, monkeypatch):
    monkeypatch.setattr(Image, "open", Mock(side_effect=AssertionError("Image decoded")))
    gt = {"meta": {"image_size": {"width": 16, "height": 16}}, "valid_line": [
        {"category": "menu.nm", "group_id": 2, "words": [{"text": "tea", "row_id": 0,
         "quad": {"x1": 0, "x2": 8, "x3": 8, "x4": 0, "y1": 0, "y2": 0, "y3": 8, "y4": 8}}]}]}
    source = Mock()
    source.select_columns.return_value = [{"ground_truth": json.dumps(gt)}]
    dataset = cli._text_cord_dataset("train", tmp_path, source)
    source.select_columns.assert_called_once_with(["ground_truth"])
    assert dataset.samples == [CordSample("cord-train-0000", "train", 0, 16, 16,
                                         ["tea"], [[0, 0, 500, 500]], ["B-ITEM_NAME"], [2])]
    assert dataset[0]["image"] is None
    with pytest.raises(ValueError, match="test split"):
        cli._text_cord_dataset("test", tmp_path, source)


@pytest.mark.parametrize("make_tagger", ["text_baseline"], indirect=True)
def test_text_alignment_and_signal_independence(make_tagger):
    tagger = make_tagger()
    encoded = tagger.encode(["teapot", "tea"], object(), image=object(), word_labels=["B-item", "O"])
    assert encoded["labels"].tolist() == [[-100, 1, -100, 0, -100, -100, -100, -100]]
    assert "bbox" not in encoded and "pixel_values" not in encoded and not tagger.use_image
    output = tagger(**encoded)
    output.loss.backward()
    assert torch.isfinite(output.loss) and tagger.model.classifier.weight.grad is not None
    assert any(getattr(layer, "gradient_checkpointing", False) for layer in tagger.model.modules())
    assert set(tagger.predict(["tea"], object(), return_hidden=True)) == {"labels", "probs", "label_probs", "hidden", "truncated"}


@pytest.mark.skipif(os.getenv("RUN_SLOW") != "1", reason="Set RUN_SLOW=1 to download XLM-R")
def test_pretrained_xlmr_forward():
    tagger = TextBaselineTagger(load_config("configs/text_baseline.yaml"))
    with torch.inference_mode():
        assert tagger(**tagger.encode(["tea"], [])).logits.shape == (1, 512, len(LABELS))


@pytest.mark.parametrize("make_tagger", ["lilt"], indirect=True)
@pytest.mark.parametrize("padding_side", ["left", "right"])
@pytest.mark.parametrize("use_layout", [False, True])
def test_lilt_boxes_and_padding(training_case, padding_side, use_layout):
    trainer = training_case(use_layout=use_layout)
    tagger = trainer.tagger
    tagger.tokenizer.padding_side = padding_side
    doc = {"words": ["teapot", "tea"], "boxes": [[-1.4, 12.6, 1100, 40], [20, 30, 50, 60]],
           "labels": ["B-item", "O"]}
    encoded = tagger.encode(doc["words"], doc["boxes"], image=object(), word_labels=doc["labels"])
    boxes = validate_boxes(doc["words"], doc["boxes"])
    for token, word in enumerate(encoded.word_ids()):
        assert encoded["bbox"][0, token].tolist() == (boxes[word] if use_layout and word is not None else [0] * 4)
    assert "pixel_values" not in encoded and encoded["bbox"].dtype == torch.long
    inputs = trainer.collate([doc, trainer.train_records[0]])
    assert inputs["bbox"].shape == (2, 5, 4)
    padding = ~inputs["attention_mask"].bool()
    assert inputs["bbox"][padding].count_nonzero() == 0 and inputs["labels"][padding].eq(-100).all()
    for row, record in enumerate([doc, trainer.train_records[0]]):
        unpadded = tagger.encode(record["words"], record["boxes"], word_labels=record["labels"], padding=False)
        torch.testing.assert_close(inputs["bbox"][row, ~padding[row]], unpadded["bbox"][0])
        torch.testing.assert_close(inputs["labels"][row, ~padding[row]], unpadded["labels"][0])
    tagger.eval()
    if not use_layout:
        with torch.inference_mode():
            expected = tagger(**encoded).logits
            encoded["bbox"].fill_(123)
            torch.testing.assert_close(tagger(**encoded).logits, expected)


@pytest.mark.parametrize("make_tagger", ["lilt"], indirect=True)
@pytest.mark.parametrize("frozen", [0, 1, 2])
def test_lilt_checkpoint_gradients_and_freezing(make_tagger, frozen, caplog):
    tagger = make_tagger(freeze_lower_layers=frozen, use_image=True)
    assert not tagger.use_image and not tagger.config["ablation"]["use_image"] and "ignores use_image" in caplog.text
    reference = make_tagger(freeze_lower_layers=frozen, gradient_checkpointing=False)
    assert all(layer.gradient_checkpointing for layer in tagger.model.lilt.encoder.layer)
    assert not any(layer.gradient_checkpointing for layer in reference.model.lilt.encoder.layer)
    for name, parameter in tagger.model.lilt.named_parameters():
        should_freeze = frozen and (not name.startswith("encoder.") or any(
            name.startswith(f"encoder.layer.{i}.") for i in range(frozen)))
        assert parameter.requires_grad == (not should_freeze)
    encoded = tagger.encode(["teapot", "tea"], [[10, 20, 30, 40]] * 2, word_labels=["B-item", "O"])
    rng = torch.get_rng_state()
    expected = reference(**encoded).loss
    expected.backward()
    torch.set_rng_state(rng)
    actual = tagger(**encoded).loss
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for actual_parameter, expected_parameter in zip(tagger.parameters(), reference.parameters()):
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad)
    with pytest.raises(ValueError, match="freeze_lower_layers"):
        make_tagger(freeze_lower_layers=3)


@pytest.mark.skipif(os.getenv("RUN_SLOW") != "1", reason="Set RUN_SLOW=1 to download LiLT")
def test_pretrained_lilt_forward():
    tagger = LiltTagger(load_config("configs/lilt.yaml"))
    with torch.inference_mode():
        assert tagger(**tagger.encode(["tea"], [[0, 0, 10, 10]])).logits.shape == (1, 512, len(LABELS))


def test_docbank_word_metrics():
    result = cli.docbank_metrics([["title", "title"], ["paragraph", "paragraph"]],
                                 [["title", "paragraph"], ["paragraph", "paragraph"]])
    assert result["val_f1_title"] == pytest.approx(2 / 3)
    assert result["val_f1_paragraph"] == pytest.approx(4 / 5)
    assert result["val_f1_abstract"] == 0
    assert result["val_f1"] == result["val_macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / len(DOCBANK_LABELS))
    assert result["val_micro_f1"] == 0.75
    assert cli.docbank_metrics([], [])["val_macro_f1"] == 0
    for gold, predicted in (([["title"]], []), ([["title"]], [[]]), ([["unknown"]], [["title"]])):
        with pytest.raises(ValueError):
            cli.docbank_metrics(gold, predicted)


@pytest.fixture
def docbank_pages():
    return [DocBankSample(f"page-{i}", "train", f"paper{i}_0", words, [[0, 0, 10, 10]] * len(words),
                          ["title"] + ["paragraph"] * (len(words) - 1))
            for i, words in enumerate((["tea"] * 9, ["teapot"] * 5, ["tea", "teapot"] * 4))]


def test_docbank_windows_count_each_word_once(make_tagger, docbank_pages):
    tagger = make_tagger(labels=list(DOCBANK_LABELS), use_image=False)
    dataset = DocBankDataset(docbank_pages, lambda words: count_word_tokens(words, tagger.tokenizer),
                             max_tokens=6, overlap_tokens=0)
    coverage = {page.sample_id: [] for page in docbank_pages}
    for record in dataset:
        coverage[record["page_id"]].extend(range(*record["word_range"]))
        assert tagger.encode(record["words"], record["boxes"], padding=False)["input_ids"].shape[1] <= 8
    assert coverage == {page.sample_id: list(range(len(page.words))) for page in docbank_pages}
    window_labels = [record["labels"] for record in dataset]
    page_labels = [page.labels for page in docbank_pages]
    assert cli.docbank_metrics(window_labels, window_labels) == cli.docbank_metrics(page_labels, page_labels)
    long_word = "teapot" * 512
    assert count_word_tokens([long_word], tagger.tokenizer)[0] > 510
    long_page = DocBankSample("long", "train", "long_0", ["tea", long_word, "tea"],
                              [[0, 0, 10, 10]] * 3, ["title"] * 3)
    windows = DocBankDataset([long_page], lambda words: count_word_tokens(words, tagger.tokenizer), max_tokens=6)
    assert [record["word_range"] for record in windows] == [(0, 1), (1, 2), (2, 3)]
    result = tagger.predict_batch(windows)[1]
    assert result["truncated"] and len(result["labels"]) == 1 and sum(result["probs"]) > 0
    fallback = tagger.predict(["teapot"] * 9, [[0, 0, 10, 10]] * 9)
    assert fallback["labels"][3:] == [DOCBANK_LABELS[0]] * 6 and fallback["probs"][3:] == [0.0] * 6


@pytest.mark.parametrize("overfit", [False, True])
def test_docbank_cli_cpu_step_and_resume(cli_inputs, docbank_pages, monkeypatch, tmp_path, capsys, overfit):
    def source(split):
        cli_inputs[1].append(split)
        return [DocBankSample(p.sample_id, split, p.basename, p.words, p.boxes, p.labels) for p in docbank_pages]
    monkeypatch.setattr(dataset_module, "load_docbank_split", source)
    counter = Mock(wraps=count_word_tokens)
    monkeypatch.setattr(dataset_module, "count_word_tokens", counter)
    args = ["--config", "configs/docbank.yaml", "--limit", "2", "--device", "cpu", "--max_steps", "1",
            "--output_dir", str(tmp_path), "--override", "max_length=8", "image_size=16",
            "training.batch_size=1", "training.grad_accum_steps=1"]
    if overfit:
        args += ["--overfit_n", "2"]
    trainer = cli.main(args)
    assert trainer.state["global_step"] == 1 and trainer.metric_fn is cli.docbank_metrics
    assert list(trainer.tagger.id2label.values()) == list(DOCBANK_LABELS) and not trainer.tagger.use_image
    assert all(call.args[1] is trainer.tagger.tokenizer for call in counter.call_args_list)
    assert cli_inputs[0].call_count == 0 and cli_inputs[1] == (["train"] if overfit else ["train", "validation"])
    assert "loaded train: pages=2, windows=" in capsys.readouterr().out
    rows = [json.loads(line) for line in (trainer.run_dir / "metrics.jsonl").read_text().splitlines()]
    evaluation = next(row for row in rows if row["kind"] == "eval")
    assert trainer.state["best_metric"] == evaluation["val_macro_f1"] == evaluation["val_f1"]
    assert evaluation["eval_seconds"] > 0 and all(f"val_f1_{label}" in evaluation for label in DOCBANK_LABELS)
    with pytest.raises(ValueError, match="word-level metric_fn"):
        Trainer(trainer.tagger, trainer.train_records, trainer.val_records, trainer.config)
    assert cli.main(args + ["--resume", "auto"]).state["global_step"] == 1


def test_docbank_split_and_model_guards(cli_inputs, monkeypatch):
    native = Mock(side_effect=AssertionError("Dataset must not load"))
    monkeypatch.setattr(cli.DocBankDataset, "from_split", native)
    with pytest.raises(ValueError, match="test split"):
        cli.docbank_records("test", object())
    for override in ("model.name=text_baseline", "model.name=lilt", "data.split=test"):
        with pytest.raises(ValueError):
            cli.main(["--config", "configs/docbank.yaml", "--override", override])
    with pytest.raises(ValueError, match="positive"):
        cli.main(["--config", "configs/docbank.yaml", "--limit", "0"])
    native.assert_not_called()
    cli.LayoutLMv3Tagger.assert_not_called()
