from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchcrf")

from docvision.models.baseline_crf import UNK, BiLSTMCRF, build_vocab, collate, encode


def test_vocab_padding_and_decode():
    vocab = build_vocab([(["Tea", "12.50"], ["B-ITEM_NAME", "B-PRICE"])])
    assert encode(["TEA", "92.00", "milk"], vocab).tolist() == [vocab["tea"], vocab["00.00"], UNK]
    short = (encode(["tea"], vocab), torch.tensor([1]))
    long = (encode(["tea", "12.50"], vocab), torch.tensor([1, 3]))
    ids, tags = collate([short, long])
    model = BiLSTMCRF(len(vocab) + 2, 6, 4)
    logits, mask = model(ids)
    alone, _ = model(ids[:1, :1])
    torch.testing.assert_close(logits[0, 0], alone[0, 0])
    assert mask.tolist() == [[True, False], [True, True]]
    assert [len(s) for s in model.decode(ids)] == [1, 2]
    loss = model.loss(ids, tags)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.crf.transitions.grad is not None


def test_resume_matches_uninterrupted_training(tmp_path):
    pytest.importorskip("datasets")
    pytest.importorskip("mlflow")
    from docvision.training.train_baseline_crf import fit

    records = [(["tea", "2"], ["B-ITEM_NAME", "B-PRICE"]), (["total"], ["O"])]
    config = {"seed": 13, "epochs": 2, "embedding_dim": 4, "hidden_size": 3, "lr": 0.01, "batch_size": 1}
    full, split = tmp_path / "full", tmp_path / "split"
    full.mkdir()
    split.mkdir()
    fit(records, records, config, full, Mock(), "cpu")
    tracker = Mock()
    tracker.log_metrics.side_effect = [None, RuntimeError("interruption")]
    with pytest.raises(RuntimeError, match="interruption"):
        fit(records, records, config, split, tracker, "cpu")
    fit(records, records, config, split, Mock(), "cpu", resume=True)
    a, b = [torch.load(folder / "last.pt", weights_only=True) for folder in (full, split)]
    assert a["step"] == b["step"] == 4
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
