"""
Linear Layer with Manual Backpropagation
========================================

Forward

    Y = XW + b

where

    X : (batch, input_dim)
    W : (input_dim, output_dim)
    b : (output_dim)

Backward

Given

    dL/dY

compute

    dL/dW
    dL/db
    dL/dX

without using autograd.

This is exactly what every deep learning framework
does internally.
"""

from __future__ import annotations

import numpy as np


class Linear:

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        seed: int = 42,
    ) -> None:

        rng = np.random.default_rng(seed)

        self.W = rng.normal(
            0.0,
            0.1,
            size=(input_dim, output_dim),
        )

        self.b = np.zeros(output_dim)

        self.X = None

    def forward(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Forward pass.

        Y = XW + b
        """

        self.X = X

        return X @ self.W + self.b

    def backward(
        self,
        grad_output: np.ndarray,
    ):
        """
        Manual backpropagation.

        grad_output = dL/dY

        Returns

            dX
            dW
            db
        """

        if self.X is None:
            raise RuntimeError(
                "forward() must be called before backward()."
            )

        #
        # dL/dW
        #
        dW = self.X.T @ grad_output

        #
        # dL/db
        #
        db = np.sum(
            grad_output,
            axis=0,
        )

        #
        # dL/dX
        #
        dX = grad_output @ self.W.T

        return dX, dW, db


def example():

    X = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    layer = Linear(
        input_dim=2,
        output_dim=3,
    )

    Y = layer.forward(X)

    grad_output = np.ones_like(Y)

    dX, dW, db = layer.backward(
        grad_output,
    )

    np.set_printoptions(
        precision=6,
        suppress=True,
    )

    print("Forward Output")
    print("----------------")
    print(Y)

    print("\ndX")
    print("----------------")
    print(dX)

    print("\ndW")
    print("----------------")
    print(dW)

    print("\ndb")
    print("----------------")
    print(db)


if __name__ == "__main__":
    example()
