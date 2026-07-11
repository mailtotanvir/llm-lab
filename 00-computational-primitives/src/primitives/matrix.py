"""
matrix.py
=========

A first-principles implementation of dense matrices.

A matrix is represented as a list of row vectors.

Only basic Python is used. No NumPy.

Notation
--------
A ∈ ℝ^(m×n)

Rows    : m
Columns : n

Implemented
-----------
- construction
- indexing
- transpose
- matrix addition
- matrix subtraction
- scalar multiplication
- matrix-vector multiplication
- matrix-matrix multiplication
- identity matrix
- trace
- Frobenius norm

Future (later commits)
----------------------
- determinant
- inverse
- LU decomposition
- QR decomposition
- eigen decomposition
"""

from __future__ import annotations

from collections.abc import Iterable
from math import sqrt

from .vector import Vector


class Matrix:
    """
    Dense real-valued matrix.

    Internally stored as a list of row vectors.
    """

    def __init__(self, rows: Iterable[Iterable[float]]) -> None:
        self._rows = [Vector(row) for row in rows]

        if len(self._rows) == 0:
            raise ValueError("Matrix cannot be empty.")

        column_count = len(self._rows[0])

        if column_count == 0:
            raise ValueError("Matrix cannot have zero columns.")

        for row in self._rows:
            if len(row) != column_count:
                raise ValueError(
                    "All rows must have the same length."
                )

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"Matrix({self.to_list()})"

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Vector:
        return self._rows[index]

    # ------------------------------------------------------------------
    # Shape
    # ------------------------------------------------------------------

    @property
    def rows(self) -> int:
        return len(self._rows)

    @property
    def cols(self) -> int:
        return len(self._rows[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def copy(self) -> Matrix:
        return Matrix(self.to_list())

    def to_list(self) -> list[list[float]]:
        return [
            row.to_list()
            for row in self._rows
        ]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _same_shape(self, other: Matrix) -> None:
        if self.shape != other.shape:
            raise ValueError(
                f"Shape mismatch: {self.shape} != {other.shape}"
            )

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Matrix):
            return False

        return self.to_list() == other.to_list()

    def __add__(self, other: Matrix) -> Matrix:
        self._same_shape(other)

        return Matrix(
            [
                (a + b).to_list()
                for a, b in zip(self._rows, other._rows, strict=True)
            ]
        )

    def __sub__(self, other: Matrix) -> Matrix:
        self._same_shape(other)

        return Matrix(
            [
                (a - b).to_list()
                for a, b in zip(self._rows, other._rows, strict=True)
            ]
        )

    def __mul__(self, scalar: float) -> Matrix:
        return Matrix(
            [
                (row * scalar).to_list()
                for row in self._rows
            ]
        )

    def __rmul__(self, scalar: float) -> Matrix:
        return self.__mul__(scalar)

    # ------------------------------------------------------------------
    # Matrix operations
    # ------------------------------------------------------------------

    def transpose(self) -> Matrix:
        """
        Return Aᵀ.
        """
        data = []

        for j in range(self.cols):
            row = []

            for i in range(self.rows):
                row.append(self._rows[i][j])

            data.append(row)

        return Matrix(data)

    @property
    def T(self) -> Matrix:
        return self.transpose()

    def matvec(self, vector: Vector) -> Vector:
        """
        Matrix-vector multiplication.

            y = A x
        """
        if self.cols != len(vector):
            raise ValueError(
                "Matrix/vector dimensions do not agree."
            )

        result = []

        for row in self._rows:
            result.append(row.dot(vector))

        return Vector(result)

    def matmul(self, other: Matrix) -> Matrix:
        """
        Matrix multiplication.

            C = A B
        """
        if self.cols != other.rows:
            raise ValueError(
                "Inner dimensions do not match."
            )

        other_t = other.transpose()

        result = []

        for row in self._rows:

            result_row = []

            for column in other_t._rows:
                result_row.append(row.dot(column))

            result.append(result_row)

        return Matrix(result)

    def __matmul__(self, other: Matrix) -> Matrix:
        return self.matmul(other)

    # ------------------------------------------------------------------
    # Matrix properties
    # ------------------------------------------------------------------

    def trace(self) -> float:
        """
        tr(A)

        Defined only for square matrices.
        """
        if self.rows != self.cols:
            raise ValueError(
                "Trace is only defined for square matrices."
            )

        total = 0.0

        for i in range(self.rows):
            total += self._rows[i][i]

        return total

    def frobenius_norm(self) -> float:
        """
        ||A||_F
        """
        total = 0.0

        for row in self._rows:
            total += row.squared_norm()

        return sqrt(total)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def zeros(cls, rows: int, cols: int) -> Matrix:
        if rows <= 0 or cols <= 0:
            raise ValueError(
                "Dimensions must be positive."
            )

        return cls(
            [
                [0.0] * cols
                for _ in range(rows)
            ]
        )

    @classmethod
    def identity(cls, size: int) -> Matrix:
        if size <= 0:
            raise ValueError(
                "Size must be positive."
            )

        data = []

        for i in range(size):
            row = [0.0] * size
            row[i] = 1.0
            data.append(row)

        return cls(data)