"""
tensor.py
=========

A minimal tensor implementation.

A tensor generalizes:

    scalar → vector → matrix → n-dimensional array

This module introduces the abstraction used by all deep learning
frameworks.

Implemented
-----------

- tensor creation
- shape
- indexing
- flatten
- reshape
- transpose (2D)
- element-wise operations
- scalar multiplication
- addition

Future extensions:

- broadcasting
- tensor contraction
- einsum
- automatic gradients
"""

from __future__ import annotations

from collections.abc import Iterable


class Tensor:
    """
    Simple dense tensor.

    Data is stored recursively as Python lists.
    """

    def __init__(
        self,
        data: Iterable,
    ) -> None:

        self.data = self._copy(data)

        self._shape = self._infer_shape(
            self.data
        )

    # -------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------

    def _copy(self, value):

        if isinstance(value, list):
            return [
                self._copy(v)
                for v in value
            ]

        return float(value)

    def _infer_shape(self, value):

        if not isinstance(value, list):
            return ()

        if len(value) == 0:
            return (0,)

        return (
            len(value),
            *
            self._infer_shape(value[0])
        )

    def _flatten(self, value):

        if not isinstance(value, list):
            return [value]

        result = []

        for item in value:
            result.extend(
                self._flatten(item)
            )

        return result

    # -------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------

    @property
    def shape(self):

        return self._shape


    def __repr__(self):

        return f"Tensor({self.data})"


    # -------------------------------------------------------------
    # Indexing
    # -------------------------------------------------------------

    def __getitem__(self, index):

        return self.data[index]


    # -------------------------------------------------------------
    # Arithmetic
    # -------------------------------------------------------------

    def __add__(
        self,
        other: Tensor,
    ) -> Tensor:

        if self.shape != other.shape:
            raise ValueError(
                "Tensor shapes differ."
            )

        return Tensor(
            self._elementwise(
                self.data,
                other.data,
                lambda a,b: a+b,
            )
        )


    def __mul__(
        self,
        scalar: float,
    ) -> Tensor:

        return Tensor(
            self._elementwise(
                self.data,
                scalar,
                lambda a,b: a*b,
            )
        )


    def __rmul__(
        self,
        scalar: float,
    ):

        return self * scalar


    def _elementwise(
        self,
        a,
        b,
        operation,
    ):

        if isinstance(a,list):

            if isinstance(b,list):

                return [
                    self._elementwise(
                        x,
                        y,
                        operation,
                    )
                    for x,y in zip(a, b, strict=True)
                ]

            return [
                self._elementwise(
                    x,
                    b,
                    operation,
                )
                for x in a
            ]

        return operation(a,b)


    # -------------------------------------------------------------
    # Shape operations
    # -------------------------------------------------------------

    def flatten(self):

        return self._flatten(
            self.data
        )


    def reshape(
        self,
        shape: tuple[int,...],
    ) -> Tensor:

        values = self.flatten()

        expected = 1

        for dimension in shape:
            expected *= dimension

        if expected != len(values):
            raise ValueError(
                "Cannot reshape tensor."
            )

        iterator = iter(values)


        def build(current_shape):

            if len(current_shape)==1:

                return [
                    next(iterator)
                    for _ in range(
                        current_shape[0]
                    )
                ]

            return [
                build(
                    current_shape[1:]
                )
                for _ in range(
                    current_shape[0]
                )
            ]


        return Tensor(
            build(shape)
        )


    def transpose(self):

        if len(self.shape) != 2:
            raise ValueError(
                "Transpose currently supports matrices only."
            )

        rows, cols = self.shape

        return Tensor(
            [
                [
                    self.data[i][j]
                    for i in range(rows)
                ]
                for j in range(cols)
            ]
        )