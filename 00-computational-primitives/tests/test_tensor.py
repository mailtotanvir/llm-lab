import pytest

from primitives.tensor import Tensor


def test_tensor_shape():

    t = Tensor(
        [
            [1,2],
            [3,4],
        ]
    )

    assert t.shape == (2,2)


def test_tensor_flatten():

    t = Tensor(
        [
            [1,2],
            [3,4],
        ]
    )

    assert t.flatten() == [
        1.0,2.0,3.0,4.0
    ]


def test_tensor_addition():

    a = Tensor(
        [[1,2]]
    )

    b = Tensor(
        [[3,4]]
    )

    assert (
        a+b
    ).data == [
        [4.0,6.0]
    ]


def test_tensor_scalar():

    t = Tensor(
        [[1,2]]
    )

    assert (
        2*t
    ).data == [
        [2.0,4.0]
    ]


def test_tensor_reshape():

    t = Tensor(
        [
            [1,2],
            [3,4],
        ]
    )

    r = t.reshape(
        (4,)
    )

    assert r.shape == (4,)


def test_invalid_reshape():

    t = Tensor([1,2,3])

    with pytest.raises(ValueError):

        t.reshape(
            (2,2)
        )


def test_transpose():

    t = Tensor(
        [
            [1,2,3],
            [4,5,6],
        ]
    )

    assert t.transpose().data == [
        [1,4],
        [2,5],
        [3,6],
    ]