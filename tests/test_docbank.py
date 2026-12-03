"""DocBank loader and subset selection tests (synthetic data, no download needed)."""

import json
import zipfile

import pytest

from docvision.data.docbank import (
    SPLITS,
    ZIP_PREFIX,
    clamp_box,
    doc_key,
    load_docbank_split,
    make_manifest,
    parse_page,
    select_subset,
)


def _names(n_docs=60, pages=(0, 3, 7)):
    return [f"{d}.tar_1401.{d:04d}.gz_paper{d}_arxiv_{p}" for d in range(n_docs) for p in pages]


SIZES = {"train": 90, "validation": 15, "test": 15}


def test_doc_key_strips_page_number():
    assert doc_key("1.tar_1401.0001.gz_infoingames_without_metric_arxiv_24") == (
        "1.tar_1401.0001.gz_infoingames_without_metric_arxiv"
    )
    assert doc_key("nopage") == "nopage"


def test_parse_page_skips_bad_lines():
    lines = [
        "Value\t237\t211\t301\t237\t0\t0\t0\tFONT\ttitle",
        "broken line",
        "\t1\t2\t3\t4\t0\t0\t0\tFONT\tparagraph",  # empty word
        "x\ta\t2\t3\t4\t0\t0\t0\tFONT\tparagraph",  # non-integer box
        "of\t308\t211\t332\t237\t0\t0\t0\tFONT\ttitle",
    ]
    words, boxes, labels = parse_page(lines)
    assert words == ["Value", "of"]
    assert boxes[0] == [237, 211, 301, 237]
    assert labels == ["title", "title"]


def test_subset_is_deterministic_and_seed_dependent():
    a = select_subset(_names(), seed=13, sizes=SIZES)
    assert a == select_subset(_names(), seed=13, sizes=SIZES)
    assert a != select_subset(_names(), seed=42, sizes=SIZES)


def test_subset_never_splits_a_document():
    chosen = select_subset(_names(), seed=13, sizes=SIZES)
    docs = {s: {doc_key(b) for b in chosen[s]} for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert docs[a].isdisjoint(docs[b])
    for s in SPLITS:
        assert 0 < len(chosen[s]) <= SIZES[s]


def test_manifest_sizes_match_splits():
    m = make_manifest(_names(), seed=13, sizes=SIZES)
    assert m["sizes"] == {s: len(m["splits"][s]) for s in SPLITS}
    assert m["name"] == "docbank_subset_v1"


def test_load_split_from_zip(tmp_path):
    names = _names(n_docs=12)
    zip_path = tmp_path / "docbank.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for n in names:
            zf.writestr(f"{ZIP_PREFIX}{n}.txt", "Hello\t1\t2\t3\t4\t0\t0\t0\tFONT\ttitle\n")
    manifest = make_manifest(names, seed=13, sizes={"train": 12, "validation": 6, "test": 6})
    manifest_path = tmp_path / "m.json"
    manifest_path.write_text(json.dumps(manifest))
    samples = list(load_docbank_split("validation", manifest_path, zip_path))
    assert len(samples) == manifest["sizes"]["validation"]
    assert samples[0].words == ["Hello"] and samples[0].labels == ["title"]
    with pytest.raises(ValueError):
        next(load_docbank_split("dev", manifest_path, zip_path))

def test_clamp_box_clips_and_orders():
    assert clamp_box([5, 6, 7, 8]) == [5, 6, 7, 8]
    assert clamp_box([-3, 10, 1200, 20]) == [0, 10, 1000, 20]
    assert clamp_box([300, 400, 100, 200]) == [100, 200, 300, 400]