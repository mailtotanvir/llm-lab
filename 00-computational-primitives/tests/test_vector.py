import math

import pytest

from primitives.vector import Vector


# ---------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------


def test_vector_creation():
    v = Vector([1, 2, 3])

    assert len(v) == 3
    assert v.to_list() == [1.0, 2.0, 3.0]


def test_empty_vector_raises():
    with pytest.raises(ValueError):
        Vector([])


# ---------------------------------------------------------------------
# Basic arithmetic
# ---------------------------------------------------------------------


def test_vector_addition():
    v = Vector([1, 2, 3])
    w = Vector([4, 5, 6])

    assert v + w == Vector([5, 7, 9])


def test_vector_subtraction():
    v = Vector([5, 7, 9])
    w = Vector([1, 2, 3])

    assert v - w == Vector([4, 5, 6])


def test_scalar_multiplication_left():
    v = Vector([1, 2, 3])

    assert 3 * v == Vector([3, 6, 9])


def test_scalar_multiplication_right():
    v = Vector([1, 2, 3])

    assert v * 2 == Vector([2, 4, 6])


def test_scalar_division():
    v = Vector([2, 4, 6])

    assert v / 2 == Vector([1, 2, 3])


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        Vector([1, 2]) / 0


# ---------------------------------------------------------------------
# Dimension mismatch
# ---------------------------------------------------------------------


def test_add_dimension_mismatch():
    with pytest.raises(ValueError):
        Vector([1, 2]) + Vector([1, 2, 3])


def test_subtract_dimension_mismatch():
    with pytest.raises(ValueError):
        Vector([1, 2]) - Vector([1])


def test_dot_dimension_mismatch():
    with pytest.raises(ValueError):
        Vector([1, 2]) .dot(Vector([1]))


# ---------------------------------------------------------------------
# Dot product
# ---------------------------------------------------------------------


def test_dot_product():
    v = Vector([1, 2, 3])
    w = Vector([4, 5, 6])

    assert v.dot(w) == 32.0


def test_dot_self_equals_squared_norm():
    v = Vector([2, -3, 6])

    assert v.dot(v) == v.squared_norm()


# ---------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------


def test_squared_norm():
    v = Vector([3, 4])

    assert v.squared_norm() == 25


def test_norm():
    v = Vector([3, 4])

    assert math.isclose(v.norm(), 5.0)


def test_zero_vector_norm():
    assert Vector.zeros(5).norm() == 0.0


# ---------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------


def test_normalize():
    v = Vector([3, 4])

    u = v.normalize()

    assert math.isclose(u.norm(), 1.0)


def test_normalize_zero_vector():
    with pytest.raises(ValueError):
        Vector.zeros(3).normalize()


# ---------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------


def test_cosine_similarity_identical():
    v = Vector([1, 2, 3])

    assert math.isclose(v.cosine_similarity(v), 1.0)


def test_cosine_similarity_orthogonal():
    v = Vector([1, 0])
    w = Vector([0, 1])

    assert math.isclose(v.cosine_similarity(w), 0.0)


def test_cosine_zero_vector():
    with pytest.raises(ValueError):
        Vector.zeros(2).cosine_similarity(Vector([1, 0]))


# ---------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------


def test_distance():
    v = Vector([0, 0])
    w = Vector([3, 4])

    assert math.isclose(v.distance(w), 5.0)


def test_distance_symmetric():
    v = Vector([1, 7, 2])
    w = Vector([9, 3, -1])

    assert math.isclose(
        v.distance(w),
        w.distance(v),
    )


def test_distance_to_self():
    v = Vector([7, 2, 5])

    assert v.distance(v) == 0.0


# ---------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------


def test_projection_x_axis():
    v = Vector([3, 4])
    x = Vector([1, 0])

    assert v.projection(x) == Vector([3, 0])


def test_projection_onto_self():
    v = Vector([5, -2])

    assert v.projection(v) == v


def test_projection_zero_vector():
    with pytest.raises(ValueError):
        Vector([1, 2]).projection(Vector.zeros(2))


# ---------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------


def test_zeros():
    assert Vector.zeros(4) == Vector([0, 0, 0, 0])


def test_ones():
    assert Vector.ones(3) == Vector([1, 1, 1])


def test_basis():
    e2 = Vector.basis(4, 2)

    assert e2 == Vector([0, 0, 1, 0])


def test_basis_out_of_range():
    with pytest.raises(IndexError):
        Vector.basis(3, 4)


# ---------------------------------------------------------------------
# Utility methods
# ---------------------------------------------------------------------


def test_copy():
    v = Vector([1, 2, 3])

    c = v.copy()

    assert c == v
    assert c is not v


def test_iteration():
    v = Vector([1, 2, 3])

    assert list(v) == [1.0, 2.0, 3.0]


def test_repr():
    v = Vector([1, 2])

    assert repr(v) == "Vector([1.0, 2.0])"