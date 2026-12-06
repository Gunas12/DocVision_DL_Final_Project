"""B1: text-only receipt tagging with a bidirectional LSTM and linear-chain CRF."""
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torchcrf import CRF

from docvision.data.schema import LABELS

PAD, UNK = 0, 1


def normalize(word):
    # Preserve separators and digit count; prices often have previously unseen values.
    return re.sub(r"\d", "0", word.casefold())


def build_vocab(receipts):
    words = sorted({normalize(word) for words, _ in receipts for word in words})
    return {word: index for index, word in enumerate(words, start=2)}


def encode(words, vocab):
    return torch.tensor([vocab.get(normalize(word), UNK) for word in words], dtype=torch.long)


def collate(batch):
    ids, tags = zip(*batch)
    return pad_sequence(ids, batch_first=True, padding_value=PAD), pad_sequence(tags, batch_first=True)


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.encoder = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(2 * hidden_size, len(LABELS))
        self.crf = CRF(len(LABELS), batch_first=True)

    def forward(self, ids):
        mask = ids.ne(PAD)
        packed = pack_padded_sequence(self.embedding(ids), mask.sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        states, _ = pad_packed_sequence(encoded, batch_first=True, total_length=ids.size(1))
        return self.classifier(states), mask

    def loss(self, ids, tags):
        emissions, mask = self(ids)
        return -self.crf(emissions, tags, mask=mask, reduction="token_mean")

    @torch.no_grad()
    def decode(self, ids):
        emissions, mask = self(ids)
        return self.crf.decode(emissions, mask=mask)
