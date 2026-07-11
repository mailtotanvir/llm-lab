import math

import pytest

from primitives.statistics import (
    correlation,
    covariance,
    cross_entropy,
    entropy,
    kl_divergence,
    mean,
    standard_deviation,
    variance,
)


def test_mean():

    assert mean([1, 2, 3, 4]) == 2.5


def test_empty_mean():

    with pytest.raises(ValueError):
        mean([])


def test_population_variance():

    assert variance(
        [1, 2, 3, 4]
    ) == 1.25


def test_sample_variance():

    assert variance(
        [1, 2, 3, 4],
        population=False,
    ) == pytest.approx(
        1.6666666667
    )


def test_standard_deviation():

    assert math.isclose(
        standard_deviation([1, 2, 3, 4]),
        math.sqrt(1.25),
    )


def test_covariance():

    assert covariance(
        [1, 2, 3],
        [1, 2, 3],
    ) == pytest.approx(
        variance([1, 2, 3])
    )


def test_correlation():

    assert correlation(
        [1, 2, 3],
        [2, 4, 6],
    ) == pytest.approx(1.0)


def test_entropy():

    value = entropy(
        [0.5, 0.5]
    )

    assert value == pytest.approx(
        math.log(2)
    )


def test_cross_entropy():

    value = cross_entropy(
        [1, 0],
        [0.8, 0.2],
    )

    assert value == pytest.approx(
        -math.log(0.8)
    )


def test_kl_identical():

    assert kl_divergence(
        [0.5, 0.5],
        [0.5, 0.5],
    ) == pytest.approx(0.0)