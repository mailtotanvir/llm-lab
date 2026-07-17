import math

from transformer.softmax import softmax


def test_softmax_sum():

    output = softmax(
        [1.0, 2.0, 3.0]
    )

    assert math.isclose(
        sum(output),
        1.0
    )


def test_softmax_positive():

    output = softmax(
        [-2.0, 0.0, 2.0]
    )

    assert all(
        value > 0
        for value in output
    )


def test_larger_value_gets_larger_probability():

    output = softmax(
        [1.0, 5.0]
    )

    assert output[1] > output[0]
