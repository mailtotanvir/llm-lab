"""
Utility functions shared across computational primitives.
"""

from __future__ import annotations

import random


def set_seed(seed: int) -> None:
    """
    Set deterministic random seed.

    Used later for:
    - sampling
    - initialization
    - experiments
    """

    random.seed(seed)


def nearly_equal(
    a: float,
    b: float,
    tolerance: float = 1e-12,
) -> bool:
    """
    Floating point comparison helper.
    """

    return abs(a - b) <= tolerance


def flatten(values: list[list[float]]) -> list[float]:
    """
    Flatten nested lists.

    Example:

    [
        [1,2],
        [3,4]
    ]

    becomes

    [1,2,3,4]
    """

    result = []

    for row in values:
        result.extend(row)

    return result