"""DocBank windowing and dataset tests (synthetic; the real-tokenizer test skips without a cache)."""

import itertools

import pytest

from docvision.data.dataset import DocBankDataset, count_word_tokens, window_ranges
from docvision.data.docbank import DocBankSample


def _covers(ranges, n):
    assert ranges[0][0] == 0 and ranges[-1][1] == n
    for (_, e1), (s2, _) in itertools.pairwise(ranges):
        assert s2 <= e1  # consecutive, overlap allowed but no gap


def test_window_ranges_no_overlap():
    r = window_ranges([100] * 12, max_tokens=510)
    assert r == [(0, 5), (5, 10), (10, 12)]
    _covers(r, 12)


def test_window_ranges_overlap_advances():
    counts = [100] * 12
    r = window_ranges(counts, max_tokens=510, overlap_tokens=200)
    _covers(r, 12)
    assert all(b - a <= 5 for a, b in r)
    assert [a for a, _ in r] == sorted({a for a, _ in r})  # strictly increasing starts
    assert r[1][0] == 3  # 200 tokens = 2 words repeated


def test_window_ranges_edge_cases():
    assert window_ranges([]) == []
    assert window_ranges([3]) == [(0, 1)]
    assert window_ranges([700, 5, 5], max_tokens=510) == [(0, 1), (1, 3)]  # giant word alone
    with pytest.raises(ValueError):
        window_ranges([1], max_tokens=10, overlap_tokens=10)


def test_windows_never_exceed_limit_except_single_word():
    counts = [1, 2, 3, 4, 5, 6, 7] * 40
    for a, b in window_ranges(counts, max_tokens=50, overlap_tokens=10):
        assert sum(counts[a:b]) <= 50 or b - a == 1


class _FakeEncoding:
    def __init__(self, ids):
        self._ids = ids

    def word_ids(self):
        return self._ids


def test_count_word_tokens_uses_word_ids():
    def fake_tokenizer(words, boxes, add_special_tokens):
        assert add_special_tokens is False and len(boxes) == len(words)
        return _FakeEncoding([0, 0, 1, 2, 2, 2])

    assert count_word_tokens(["a", "b", "c"], fake_tokenizer) == [2, 1, 3]
    assert count_word_tokens([], fake_tokenizer) == []


def _sample(i, n):
    return DocBankSample(
        sample_id=f"docbank-train-{i:05d}",
        split="train",
        basename=f"p{i}",
        words=[f"w{i}_{k}" for k in range(n)],
        boxes=[[k, k, k + 1, k + 1] for k in range(n)],
        labels=["paragraph"] * n,
    )


def test_dataset_windows_cover_pages_and_use_string_labels():
    samples = [_sample(0, 25), _sample(1, 3), _sample(2, 0)]
    ds = DocBankDataset(samples, lambda w: [100] * len(w))  # 5 words per window
    assert len(ds) == 6  # 25 words -> 5 windows, 3 words -> 1 window, empty page -> none
    page0 = [w for w in ds if w["page_id"] == "docbank-train-00000"]
    assert [w for item in page0 for w in item["words"]] == samples[0].words
    assert all(isinstance(lab, str) for item in ds for lab in item["labels"])
    assert all(item["image"] is None and item["split"] == "train" for item in ds)
    assert ds[0]["id"] == "docbank-train-00000-w0" and ds[0]["word_range"] == (0, 5)
    assert all(len(i["words"]) == len(i["boxes"]) == len(i["labels"]) for i in ds)


def test_dataset_limit():
    ds = DocBankDataset([_sample(i, 6) for i in range(5)], lambda w: [100] * len(w), limit=2)
    assert {w["page_id"] for w in ds} == {"docbank-train-00000", "docbank-train-00001"}


def test_real_tokenizer_counts():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("microsoft/layoutlmv3-base", local_files_only=True)
    except OSError:
        pytest.skip("layoutlmv3 tokenizer not cached")
    counts = count_word_tokens(["Value", "of", "noncooperative", "information"], tok)
    assert len(counts) == 4 and all(c >= 1 for c in counts) and counts[2] > 1