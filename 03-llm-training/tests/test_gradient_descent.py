import math

import pytest

from src.training.gradient_descent import GradientDescent


def test_single_gradient_descent_step():
    optimizer = GradientDescent(learning_rate=0.1)

    parameter = 5.0
    gradient = 2.0

    updated = optimizer.step(parameter, gradient)

    assert math.isclose(updated, 4.8)


def test_negative_gradient_increases_parameter():
    optimizer = GradientDescent(learning_rate=0.1)

    parameter = 5.0
    gradient = -2.0

    updated = optimizer.step(parameter, gradient)

    assert math.isclose(updated, 5.2)


def test_zero_gradient_leaves_parameter_unchanged():
    optimizer = GradientDescent(learning_rate=0.1)

    parameter = 3.14159
    gradient = 0.0

    updated = optimizer.step(parameter, gradient)

    assert math.isclose(updated, parameter)


def test_multiple_parameter_update():
    optimizer = GradientDescent(learning_rate=0.5)

    parameters = [1.0, 2.0, 3.0]
    gradients = [0.2, -0.4, 1.0]

    updated = optimizer.step_many(parameters, gradients)

    expected = [
        0.9,   # 1.0 - 0.5 * 0.2
        2.2,   # 2.0 - 0.5 * (-0.4)
        2.5,   # 3.0 - 0.5 * 1.0
    ]

    for u, e in zip(updated, expected):
        assert math.isclose(u, e)


def test_learning_rate_must_be_positive():
    with pytest.raises(ValueError):
        GradientDescent(0)

    with pytest.raises(ValueError):
        GradientDescent(-0.1)


def test_parameter_gradient_length_mismatch():
    optimizer = GradientDescent(0.1)

    with pytest.raises(ValueError):
        optimizer.step_many(
            [1.0, 2.0],
            [0.5],
        )
