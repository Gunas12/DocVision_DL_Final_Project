"""XLM-R text-only baseline using the shared word-level tagger contract."""

import copy

from transformers import AutoTokenizer, XLMRobertaForTokenClassification

from docvision.data.schema import LABELS
from docvision.models.layoutlmv3_tagger import (
    WordTagger,
    _reject_test_split,
    align_word_labels,
)


class TextBaselineTagger(WordTagger):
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
        self.use_image = self.use_layout = False
        self.config.setdefault("ablation", {}).update(use_image=False, use_layout=False)
        source = config["model"]["pretrained"]
        self.model = model or XLMRobertaForTokenClassification.from_pretrained(
            source, num_labels=len(labels), id2label=self.id2label, label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )
        if self.model.config.num_labels != len(labels):
            raise ValueError("Injected model must match the label count")
        self.model.config.id2label, self.model.config.label2id = self.id2label, self.label2id
        self._tokenizer = tokenizer or AutoTokenizer.from_pretrained(source, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("TextBaselineTagger requires a fast tokenizer for word alignment")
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
        self._tokenizer = value

    def encode(self, words, boxes, image=None, word_labels=None, *, padding="max_length"):
        """Ignore boxes/images and label only each word's first subtoken."""
        if word_labels is not None and len(word_labels) != len(words):
            raise ValueError("One label is required per word")
        encoded = self.tokenizer(words, is_split_into_words=True, padding=padding,
                                 truncation=True, max_length=self.config.get("max_length", 512), return_tensors="pt")
        if word_labels is not None:
            align_word_labels(encoded, word_labels, self.label2id)
        return encoded

    def forward(self, **inputs):
        inputs.pop("bbox", None)
        inputs.pop("pixel_values", None)
        return self.model(**inputs)
