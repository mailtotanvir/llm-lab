"""
statistics.py
=============

Statistical primitives used throughout machine learning.

Implemented from first principles.

Topics
------

- mean
- variance
- standard deviation
- covariance
- correlation
- entropy
- cross entropy
- KL divergence

These concepts appear everywhere in ML:

- loss functions
- model evaluation
- information theory
- optimization
- language modeling
"""

from __future__ import annotations

from math import log, sqrt

from .utils import nearly_equal


def mean(values: list[float]) -> float:
    """
    Arithmetic mean.

        μ = (1/n) Σxᵢ
    """

    if len(values) == 0:
        raise ValueError("Cannot calculate mean of empty list.")

    return sum(values) / len(values)


def variance(
    values: list[float],
    population: bool = True,
) -> float:
    """
    Variance.

    Population:

        σ² = Σ(xᵢ-μ)² / n


    Sample:

        s² = Σ(xᵢ-μ)² / (n-1)
    """

    n = len(values)

    if n == 0:
        raise ValueError("Empty dataset.")

    if not population and n == 1:
        raise ValueError(
            "Sample variance requires at least two values."
        )

    mu = mean(values)

    total = sum(
        (x - mu) ** 2
        for x in values
    )

    denominator = n if population else n - 1

    return total / denominator


def standard_deviation(
    values: list[float],
    population: bool = True,
) -> float:
    """
    σ = sqrt(variance)
    """

    return sqrt(
        variance(values, population)
    )


def covariance(
    x: list[float],
    y: list[float],
) -> float:
    """
    Covariance.

        Cov(X,Y)=E[(X-μx)(Y-μy)]
    """

    if len(x) != len(y):
        raise ValueError(
            "Datasets must have equal length."
        )

    if len(x) == 0:
        raise ValueError(
            "Empty datasets."
        )

    mx = mean(x)
    my = mean(y)

    total = 0.0

    for a, b in zip(x, y, strict=True):
        total += (a - mx) * (b - my)

    return total / len(x)


def correlation(
    x: list[float],
    y: list[float],
) -> float:
    """
    Pearson correlation coefficient.

        ρ = Cov(X,Y)/(σxσy)
    """

    denominator = (
        standard_deviation(x)
        *
        standard_deviation(y)
    )

    if nearly_equal(denominator, 0):
        raise ValueError(
            "Correlation undefined."
        )

    return covariance(x, y) / denominator


def entropy(probabilities: list[float]) -> float:
    """
    Shannon entropy.

        H(X)=-Σp(x)log(p(x))
    """

    total = 0.0

    for p in probabilities:

        if p < 0:
            raise ValueError(
                "Probability cannot be negative."
            )

        if p == 0:
            continue

        total -= p * log(p)

    return total


def cross_entropy(
    true_distribution: list[float],
    predicted_distribution: list[float],
) -> float:
    """
    Cross entropy.

        H(p,q)=-Σp(x)log(q(x))
    """

    if len(true_distribution) != len(
        predicted_distribution
    ):
        raise ValueError(
            "Distribution lengths differ."
        )

    total = 0.0

    for p, q in zip(
        true_distribution,
        predicted_distribution,
        strict=True,
    ):

        if q <= 0:
            raise ValueError(
                "Predicted probabilities must be positive."
            )

        if p == 0:
            continue

        total -= p * log(q)

    return total


def kl_divergence(
    p: list[float],
    q: list[float],
) -> float:
    """
    KL divergence.

        DKL(P||Q)=Σp(x)log(p(x)/q(x))
    """

    if len(p) != len(q):
        raise ValueError(
            "Distribution lengths differ."
        )

    total = 0.0

    for px, qx in zip(p, q, strict=True):

        if px == 0:
            continue

        if px < 0 or qx <= 0:
            raise ValueError(
                "Invalid probability."
            )

        total += px * log(px / qx)

    return total