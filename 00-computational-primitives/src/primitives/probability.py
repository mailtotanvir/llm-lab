"""
probability.py
==============

Probability primitives required for modern language models.

Includes:

- softmax
- log softmax
- Bernoulli distribution
- Gaussian distribution
- temperature scaling
- top-k sampling
- top-p sampling
"""

from __future__ import annotations

import random
from math import exp, log, pi, sqrt


def softmax(values: list[float]) -> list[float]:
    """
    Numerically stable softmax.

        softmax(xᵢ)=eˣⁱ/Σeˣʲ
    """

    maximum = max(values)

    exps = [
        exp(x - maximum)
        for x in values
    ]

    total = sum(exps)

    return [
        e / total
        for e in exps
    ]


def log_softmax(
    values: list[float],
) -> list[float]:

    probabilities = softmax(values)

    return [
        log(p)
        for p in probabilities
    ]


def bernoulli_sample(
    probability: float,
) -> int:

    if not 0 <= probability <= 1:
        raise ValueError(
            "Probability must be between zero and one."
        )

    return 1 if random.random() < probability else 0


def gaussian_pdf(
    x: float,
    mean: float = 0.0,
    std: float = 1.0,
) -> float:
    """
    Normal distribution density.
    """

    coefficient = (
        1 /
        (std * sqrt(2 * pi))
    )

    exponent = (
        -((x - mean) ** 2)
        /
        (2 * std ** 2)
    )

    return coefficient * exp(exponent)


def apply_temperature(
    logits: list[float],
    temperature: float,
) -> list[float]:

    if temperature <= 0:
        raise ValueError(
            "Temperature must be positive."
        )

    return [
        x / temperature
        for x in logits
    ]


def top_k(
    probabilities: list[float],
    k: int,
) -> list[int]:

    indexed = list(
        enumerate(probabilities)
    )

    indexed.sort(
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        index
        for index, _ in indexed[:k]
    ]


def top_p(
    probabilities: list[float],
    p: float,
) -> list[int]:

    indexed = sorted(
        enumerate(probabilities),
        key=lambda x: x[1],
        reverse=True,
    )

    total = 0.0
    selected = []

    for index, probability in indexed:

        total += probability
        selected.append(index)

        if total >= p:
            break

    return selected