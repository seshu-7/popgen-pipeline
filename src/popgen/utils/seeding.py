"""Seed the global RNGs.

One seed from config drives everything stochastic. This seeds ``random`` and NumPy's
global RNG; scikit-learn estimators get ``random_state`` explicitly in
:mod:`popgen.analyze`.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed ``random`` and NumPy's global RNG.

    Also sets ``PYTHONHASHSEED`` (only affects child interpreters, but harmless here).
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
