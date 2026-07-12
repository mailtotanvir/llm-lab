"""Trainable parameters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tensor_value import TensorValue
from .value import Value


@dataclass
class Parameter:
    """Trainable model parameter."""

    value: object

    def __init__(
        self,
        value,
    ) -> None:

        if isinstance(value, Value):
            self.value = value

            scalar = float(value.data)

            self.data = np.array(
                scalar,
                dtype=float,
            )

        else:
            self.data = np.asarray(
                value,
                dtype=float,
            )

            self.value = Value(float(self.data.reshape(-1)[0]))

        self.grad = np.zeros_like(self.data)

        self.requires_grad = True

        self.tensor = TensorValue(self.data)

        self.tensor.parameter = self

    def backward(self):

        self.value.backward()

    def zero_grad(self):

        self.grad[...] = 0.0

        if hasattr(self.value, "grad"):
            self.value.grad = 0.0

        self.tensor.grad[...] = 0.0

    def sync_grad(self):

        self.grad = self.tensor.grad.copy()

    def __repr__(self):

        return f"Parameter(shape={self.data.shape})"
