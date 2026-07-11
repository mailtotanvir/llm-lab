import pytest

from primitives.positional_encoding import (
    add_position,
    rotate_pair,
    sinusoidal_encoding,
)


def test_encoding_dimension():

    result = sinusoidal_encoding(
        0,
        8,
    )

    assert len(result)==8


def test_encoding_changes_position():

    a = sinusoidal_encoding(
        0,
        8,
    )

    b = sinusoidal_encoding(
        1,
        8,
    )

    assert a != b


def test_add_position():

    result = add_position(
        [1,2],
        [3,4],
    )

    assert result == [
        4,
        6,
    ]


def test_dimension_error():

    with pytest.raises(ValueError):

        add_position(
            [1],
            [1,2],
        )


def test_rotation():

    x,y = rotate_pair(
        1,
        0,
        0,
    )

    assert x == pytest.approx(1)

    assert y == pytest.approx(0)