import math

import pytest

from primitives.matrix import Matrix
from primitives.vector import Vector


def test_matrix_creation():
    m = Matrix([
        [1, 2],
        [3, 4],
    ])

    assert m.shape == (2, 2)


def test_empty_matrix():
    with pytest.raises(ValueError):
        Matrix([])


def test_inconsistent_rows():
    with pytest.raises(ValueError):
        Matrix([
            [1, 2],
            [3],
        ])


def test_matrix_addition():
    a = Matrix([
        [1, 2],
        [3, 4],
    ])

    b = Matrix([
        [5, 6],
        [7, 8],
    ])

    assert a + b == Matrix([
        [6, 8],
        [10, 12],
    ])


def test_matrix_subtraction():
    a = Matrix([
        [5, 6],
        [7, 8],
    ])

    b = Matrix([
        [1, 2],
        [3, 4],
    ])

    assert a - b == Matrix([
        [4, 4],
        [4, 4],
    ])


def test_scalar_multiplication():
    a = Matrix([
        [1, 2],
        [3, 4],
    ])

    assert 2 * a == Matrix([
        [2, 4],
        [6, 8],
    ])


def test_transpose():
    a = Matrix([
        [1, 2, 3],
        [4, 5, 6],
    ])

    assert a.T == Matrix([
        [1, 4],
        [2, 5],
        [3, 6],
    ])


def test_matrix_vector_multiplication():

    a = Matrix([
        [1, 2],
        [3, 4],
    ])

    x = Vector([5, 6])

    assert a.matvec(x) == Vector([17, 39])


def test_matrix_multiplication():

    a = Matrix([
        [1, 2],
        [3, 4],
    ])

    b = Matrix([
        [5, 6],
        [7, 8],
    ])

    assert a @ b == Matrix([
        [19, 22],
        [43, 50],
    ])


def test_invalid_matmul():

    a = Matrix([
        [1, 2, 3],
    ])

    b = Matrix([
        [1, 2],
    ])

    with pytest.raises(ValueError):
        a @ b


def test_identity():

    identity = Matrix.identity(3)

    assert identity == Matrix([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ])


def test_zero_matrix():

    assert Matrix.zeros(2, 3) == Matrix([
        [0, 0, 0],
        [0, 0, 0],
    ])


def test_trace():

    a = Matrix([
        [1, 2],
        [3, 4],
    ])

    assert a.trace() == 5


def test_trace_non_square():

    with pytest.raises(ValueError):
        Matrix([
            [1, 2, 3],
        ]).trace()


def test_frobenius_norm():

    a = Matrix([
        [1, 2],
        [3, 4],
    ])

    assert math.isclose(
        a.frobenius_norm(),
        math.sqrt(30),
    )


def test_to_list():

    a = Matrix([
        [1, 2],
        [3, 4],
    ])

    assert a.to_list() == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]