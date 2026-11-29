"""Global seeding for reproducible runs (Python, NumPy and PyTorch when installed)."""

from __future__ import annotations

import os
import random

DEFAULT_SEEDS = (13, 42, 2024)  # the three project seeds


def seed_everything(seed: int = 13, deterministic: bool = False) -> int:
    """Seed every random number generator that is available and return the seed.

    NumPy and PyTorch are imported lazily so that CI and light scripts work without them.
    ``deterministic=True`` also asks PyTorch for deterministic kernels (slower, and some
    operations only warn); leave it off unless exact bitwise reproducibility is needed.
    ``PYTHONHASHSEED`` set here only affects subprocesses; set it before starting Python
    if hash-order determinism matters inside the current process.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
    return seed