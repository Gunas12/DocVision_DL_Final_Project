"""LiLT text + layout tagger; the default checkpoint is MIT licensed."""

import copy
import logging

import torch
from transformers import LayoutLMv3TokenizerFast, LiltForTokenClassification

from docvision.data.schema import LABELS
from docvision.models.layoutlmv3_tagger import (
    WordTagger,
    _reject_test_split,
    align_word_labels,
    validate_boxes,
)


class LiltTagger(WordTagger):
    """Use the checkpoint's LayoutLMv3 tokenizer, without an image processor."""

    use_image = False

    def __init__(self, config, labels=None, *, model=None, tokenizer=None, device="cpu"):
        super().__init__()
        _reject_test_split(config)
        self.config = copy.deepcopy(config)
        labels = config.get("labels") if labels is None else labels
        labels = LABELS if labels is None else labels
        if not isinstance(labels, list) or not labels or any(
            not isinstance(label, str) or not label for label in labels
        ) or len(set(labels)) != len(labels):
            raise ValueError("Provide a nonempty list of unique label strings")
        self.id2label = dict(enumerate(labels))
        self.label2id = {label: i for i, label in self.id2label.items()}
        self.config["labels"] = labels.copy()
        ablation = self.config.setdefault("ablation", {})
        if ablation.get("use_image", False):
            logging.getLogger(__name__).warning("LiLT ignores use_image=true; images are unsupported")
        ablation["use_image"] = False
        self.use_layout = ablation.get("use_layout", True)
        source = config["model"].get("pretrained", "SCUT-DLVCLab/lilt-roberta-en-base")
        self.model = model or LiltForTokenClassification.from_pretrained(
            source, num_labels=len(labels), id2label=self.id2label, label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )
        if self.model.config.num_labels != len(labels):
            raise ValueError("Injected model must match the label count")
        self.model.config.id2label, self.model.config.label2id = self.id2label, self.label2id
        self.tokenizer = tokenizer or LayoutLMv3TokenizerFast.from_pretrained(source, add_prefix_space=True)
        count = ablation.get("freeze_lower_layers", 0)
        if not isinstance(count, int) or not 0 <= count <= self.model.config.num_hidden_layers:
            raise ValueError("freeze_lower_layers must be within the encoder depth")
        if count:
            for name, parameter in self.model.lilt.named_parameters():
                if not name.startswith("encoder.") or any(
                    name.startswith(f"encoder.layer.{i}.") for i in range(count)
                ):
                    parameter.requires_grad_(False)
        if config.get("gradient_checkpointing", False):
            enable = getattr(self.model, "activation_checkpointing_enable", None)
            if callable(enable):
                enable(activation_checkpointing_kwargs={"use_reentrant": False})
            else:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.to(device)

    @property
    def tokenizer(self):
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value):
        if not value.is_fast or "bbox" not in value.model_input_names:
            raise ValueError("LiLT requires a fast tokenizer supporting word boxes")
        for name in ("cls_token_box", "sep_token_box", "pad_token_box"):
            setattr(value, name, [0, 0, 0, 0])
        self._tokenizer = value

    def encode(self, words, boxes, image=None, word_labels=None, *, padding="max_length"):
        boxes = validate_boxes(words, boxes)
        if word_labels is not None and len(word_labels) != len(words):
            raise ValueError("One label is required per word")
        encoded = self.tokenizer(words, boxes=boxes, padding=padding, truncation=True,
                                 max_length=self.config.get("max_length", 512), return_tensors="pt")
        if not self.use_layout:
            encoded["bbox"].zero_()
        if word_labels is not None:
            align_word_labels(encoded, word_labels, self.label2id)
        return encoded

    def forward(self, **inputs):
        inputs.pop("pixel_values", None)
        if not self.use_layout and "bbox" in inputs:
            inputs["bbox"] = torch.zeros_like(inputs["bbox"])
        return self.model(**inputs)
