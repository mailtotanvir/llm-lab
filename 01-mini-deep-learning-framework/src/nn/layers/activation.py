"""Activation layers."""

from __future__ import annotations

import numpy as np

from ..core import Module, TensorValue


class ReLU(Module):
    """Rectified linear unit."""

    def forward(
        self,
        x,
    ):

        if isinstance(x, TensorValue):
            output = TensorValue(
                np.maximum(
                    x.data,
                    0,
                ),
                _children=(x,),
                _op="relu",
            )

            def _backward():

                x.grad += (x.data > 0) * output.grad

            output._backward = _backward

            return output

        return np.maximum(
            x,
            0,
        )


class Tanh(Module):
    """Hyperbolic tangent."""

    def forward(
        self,
        x,
    ):

        if isinstance(x, TensorValue):
            return x.tanh()

        return np.tanh(x)


class Sigmoid(Module):
    """Sigmoid activation."""

    def forward(
        self,
        x,
    ):

        if isinstance(x, TensorValue):
            output = TensorValue(
                1 / (1 + np.exp(-x.data)),
                _children=(x,),
                _op="sigmoid",
            )

            def _backward():

                x.grad += output.data * (1 - output.data) * output.grad

            output._backward = _backward

            return output

        return 1 / (1 + np.exp(-x))
