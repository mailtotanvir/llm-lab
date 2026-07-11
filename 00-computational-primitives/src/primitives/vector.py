"""
vector.py
=========

A first-principles implementation of finite-dimensional vectors.

This module intentionally avoids NumPy. Every operation is implemented using
basic Python so that the underlying mathematics is completely transparent.

A Vector is viewed as an element of ℝⁿ.

Notation
--------
v = (v₁, v₂, ..., vₙ)

Implemented Operations
----------------------
- addition
- subtraction
- scalar multiplication
- dot product
- norm
- normalization
- cosine similarity
- Euclidean distance
- projection

Complexities
------------
Addition              O(n)
Subtraction           O(n)
Scalar multiply       O(n)
Dot product           O(n)
Norm                  O(n)
Normalize             O(n)
Distance              O(n)
Projection            O(n)

This module forms the computational foundation for everything that follows:
matrices, tensors, embeddings, gradients, and attention.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from math import sqrt


class Vector:
    """
    Finite-dimensional real vector.

    Examples
    --------
    >>> v = Vector([1, 2, 3])
    >>> w = Vector([4, 5, 6])

    >>> v + w
    Vector([5.0, 7.0, 9.0])

    >>> v.dot(w)
    32.0

    >>> v.norm()
    3.7416573867739413
    """

    def __init__(self, values: Iterable[float]) -> None:
        self._values = [float(v) for v in values]

        if len(self._values) == 0:
            raise ValueError("Vector cannot be empty.")

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"Vector({self._values})"

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[float]:
        return iter(self._values)

    def __getitem__(self, index: int) -> float:
        return self._values[index]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_same_dimension(self, other: Vector) -> None:
        if len(self) != len(other):
            raise ValueError(
                f"Dimension mismatch ({len(self)} != {len(other)})"
            )

    # ------------------------------------------------------------------
    # Basic arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other: Vector) -> Vector:
        self._check_same_dimension(other)

        return Vector(
            a + b
            for a, b in zip(self, other, strict=True)
        )

    def __sub__(self, other: Vector) -> Vector:
        self._check_same_dimension(other)

        return Vector(
            a - b
            for a, b in zip(self, other, strict=True)
        )

    def __mul__(self, scalar: float) -> Vector:
        return Vector(v * float(scalar) for v in self)

    def __rmul__(self, scalar: float) -> Vector:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> Vector:
        scalar = float(scalar)

        if scalar == 0:
            raise ZeroDivisionError("Division by zero.")

        return Vector(v / scalar for v in self)

    # ------------------------------------------------------------------
    # Equality
    # ------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector):
            return False

        if len(self) != len(other):
            return False

        tolerance = 1e-12

        return all(
            abs(a - b) < tolerance
            for a, b in zip(self, other, strict=True)
        )

    # ------------------------------------------------------------------
    # Linear algebra
    # ------------------------------------------------------------------

    def dot(self, other: Vector) -> float:
        """
        Dot product.

        v · w = Σ(vᵢwᵢ)
        """
        self._check_same_dimension(other)

        total = 0.0

        for a, b in zip(self, other, strict=True):
            total += a * b

        return total

    def squared_norm(self) -> float:
        """
        ||v||²
        """
        return self.dot(self)

    def norm(self) -> float:
        """
        Euclidean (L2) norm.

            ||v|| = sqrt(v·v)
        """
        return sqrt(self.squared_norm())

    def normalize(self) -> Vector:
        """
        Unit vector.

            v / ||v||
        """
        magnitude = self.norm()

        if magnitude == 0:
            raise ValueError(
                "Cannot normalize the zero vector."
            )

        return self / magnitude

    def cosine_similarity(self, other: Vector) -> float:
        """
        cos(θ) = (v·w)/(||v|| ||w||)
        """
        denominator = self.norm() * other.norm()

        if denominator == 0:
            raise ValueError(
                "Cosine similarity is undefined for zero vectors."
            )

        return self.dot(other) / denominator

    def distance(self, other: Vector) -> float:
        """
        Euclidean distance.

            ||v - w||
        """
        return (self - other).norm()

    def projection(self, other: Vector) -> Vector:
        """
        Projection of self onto other.

            proj_other(v)

        Formula

            (v·u)/(u·u) * u
        """
        denominator = other.squared_norm()

        if denominator == 0:
            raise ValueError(
                "Cannot project onto the zero vector."
            )

        coefficient = self.dot(other) / denominator

        return coefficient * other

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def to_list(self) -> list[float]:
        """
        Return a copy of the underlying data.
        """
        return list(self._values)

    def copy(self) -> Vector:
        """
        Deep copy.
        """
        return Vector(self._values)

    @classmethod
    def zeros(cls, dimension: int) -> Vector:
        """
        Construct the zero vector.

        Parameters
        ----------
        dimension : int
            Number of components.
        """
        if dimension <= 0:
            raise ValueError(
                "Dimension must be positive."
            )

        return cls([0.0] * dimension)

    @classmethod
    def ones(cls, dimension: int) -> Vector:
        """
        Construct the all-ones vector.
        """
        if dimension <= 0:
            raise ValueError(
                "Dimension must be positive."
            )

        return cls([1.0] * dimension)

    @classmethod
    def basis(cls, dimension: int, index: int) -> Vector:
        """
        Standard basis vector.

        Example
        -------
        basis(4, 2)

        returns

            [0,0,1,0]
        """
        if dimension <= 0:
            raise ValueError(
                "Dimension must be positive."
            )

        if not 0 <= index < dimension:
            raise IndexError(
                "Basis index out of range."
            )

        values = [0.0] * dimension
        values[index] = 1.0

        return cls(values)