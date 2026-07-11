import math

import pytest

from primitives.probability import (
    apply_temperature,
    gaussian_pdf,
    log_softmax,
    softmax,
    top_k,
    top_p,
)


def test_softmax_sum():

    values = softmax([1, 2, 3])

    assert sum(values) == pytest.approx(1.0)


def test_softmax_order():

    values = softmax([1, 2, 3])

    assert values[2] > values[1] > values[0]


def test_log_softmax():

    values = log_softmax([1, 2])

    assert math.isclose(
        math.exp(values[0]) +
        math.exp(values[1]),
        1.0,
    )


def test_gaussian_center():

    assert gaussian_pdf(0) > gaussian_pdf(5)


def test_temperature():

    assert apply_temperature(
        [2, 4],
        2,
    ) == [1, 2]


def test_top_k():

    assert top_k(
        [0.1,0.7,0.2],
        1,
    ) == [1]


def test_top_p():

    result = top_p(
        [0.7,0.2,0.1],
        0.8,
    )

    assert result == [0,1]