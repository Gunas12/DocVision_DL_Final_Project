"""Pages that must reach a reviewer although every extracted field looks fine."""

import pytest

Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")

from docvision.models.relation_head import RelationHead, load_head, weights_id
from docvision.pipeline import infer as pipeline
from docvision.validation.rules import validate

RULES_OFF = {
    "arithmetic": False,
    "formats": False,
    "missing_fields": False,
    "confidence": False,
}


class _OCR:
    def __init__(self, words):
        self.info = {"active": "fixture"}
        self.words = words

    def extract(self, image):
        return self.words, [[0, 30 * i, 100, 30 * i + 20] for i in range(len(self.words))]


def _infer(words, labels, **extra):
    def predictor(words, boxes, image):
        return {"labels": labels, "probs": [0.99] * len(words), **extra}

    return pipeline.infer(
        Image.new("RGB", (50, 50)),
        ocr_engine=_OCR(words),
        predictor=predictor,
        validation_options=RULES_OFF,
    )


def _kinds(result):
    return [flag["kind"] for flag in result["review_flags"]]


def test_two_different_totals_are_flagged_and_both_are_named():
    result = _infer(["8.00", "Rounded", "9.00"], ["B-TOTAL", "O", "B-TOTAL"])

    assert _kinds(result) == ["conflict"]
    assert "8.00" in result["review_flags"][0]["message"]
    assert "9.00" in result["review_flags"][0]["message"]


def test_a_total_printed_twice_is_not_a_conflict():
    result = _infer(["8,000", "Card", "8.000"], ["B-TOTAL", "O", "B-TOTAL"])

    assert not result["needs_review"]


def test_truncated_page_is_flagged():
    assert _kinds(_infer(["8.00"], ["B-TOTAL"], truncated=True)) == ["truncated"]


@pytest.mark.parametrize(("words", "labels"), [([], []), (["Thanks"], ["O"])])
def test_page_without_fields_is_never_auto_approved(words, labels):
    assert _infer(words, labels)["needs_review"]


def test_warnings_survive_a_change_of_the_rules():
    result = _infer(["8.00"], ["B-TOTAL"], truncated=True)

    assert _kinds(validate(validate(result, 0.5), 0.0, RULES_OFF)) == ["truncated"]


@pytest.mark.parametrize("trained_on_this_tagger", [True, False])
def test_relation_head_is_used_only_with_its_own_tagger(
    monkeypatch, tmp_path, trained_on_this_tagger
):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    head = RelationHead(2)
    head.tagger = weights_id(tmp_path) if trained_on_this_tagger else "another tagger"
    path = tmp_path / "head.npz"
    head.save(path)
    assert load_head(str(path)).tagger == head.tagger

    def predict(words, boxes, image, return_hidden=False):
        return {
            "labels": ["B-TOTAL"],
            "probs": [0.9],
            "hidden": np.zeros((1, 2)) if return_hidden else None,
        }

    monkeypatch.setenv("DOCVISION_RELATION_HEAD", str(path))
    monkeypatch.setattr(pipeline, "_model_dir", lambda family: str(tmp_path))
    monkeypatch.setattr(pipeline, "_configured_predictor", lambda name: predict)

    output = pipeline._prediction(["8.00"], [[0, 0, 9, 9]], None, None, "lilt")

    assert ("relation_head" in output) is trained_on_this_tagger


def test_head_saved_before_the_tagger_was_recorded_still_loads(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, weights=np.zeros(12), bias=0.0, threshold=0.4)

    assert RelationHead.load(path).tagger == ""
