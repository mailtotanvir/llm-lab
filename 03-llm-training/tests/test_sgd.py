import math

import pytest

from src.training.sgd import SGD


def test_single_parameter_update():
    optimizer = SGD(learning_rate=0.1)

    parameter = 5.0
    gradient = 2.0

    updated = optimizer.step(
        parameter,
        gradient,
    )

    assert math.isclose(
        updated,
        4.8,
    )


def test_negative_gradient_moves_up():
    optimizer = SGD(learning_rate=0.1)

    parameter = 5.0
    gradient = -2.0

    updated = optimizer.step(
        parameter,
        gradient,
    )

    assert math.isclose(
        updated,
        5.2,
    )


def test_create_batches():
    optimizer = SGD()

    data = [
        1,
        2,
        3,
        4,
        5,
        6,
    ]

    batches = optimizer.create_batches(
        data,
        batch_size=2,
    )

    assert len(batches) == 3

    flattened = []

    for batch in batches:
        flattened.extend(batch)

    assert sorted(flattened) == data


def test_batch_size_larger_than_dataset():
    optimizer = SGD()

    data = [
        1,
        2,
        3,
    ]

    batches = optimizer.create_batches(
        data,
        batch_size=10,
    )

    assert len(batches) == 1
    assert sorted(batches[0]) == data


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        SGD(learning_rate=0)

    with pytest.raises(ValueError):
        SGD(learning_rate=-1)


def test_invalid_batch_size():
    optimizer = SGD()

    with pytest.raises(ValueError):
        optimizer.create_batches(
            [1, 2, 3],
            batch_size=0,
        )
