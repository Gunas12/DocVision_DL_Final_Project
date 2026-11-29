import os
import random

import pytest

from docvision.utils.seed import DEFAULT_SEEDS, seed_everything


def test_python_rng_is_reproducible():
    seed_everything(13)
    a = [random.random() for _ in range(5)]
    seed_everything(13)
    assert a == [random.random() for _ in range(5)]
    seed_everything(42)
    assert a != [random.random() for _ in range(5)]


def test_returns_seed_and_sets_hashseed():
    assert seed_everything(2024) == 2024
    assert os.environ["PYTHONHASHSEED"] == "2024"


def test_numpy_rng_is_reproducible():
    np = pytest.importorskip("numpy")
    seed_everything(13)
    a = np.random.rand(5)
    seed_everything(13)
    assert (a == np.random.rand(5)).all()


def test_project_seeds():
    assert DEFAULT_SEEDS == (13, 42, 2024)