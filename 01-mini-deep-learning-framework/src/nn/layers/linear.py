"""Linear layer."""

from __future__ import annotations

import numpy as np

from ..core import Module, Parameter, TensorValue


class Linear(Module):
    """
    Fully connected layer.

    y = xW + b
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
    ) -> None:

        scale = 1 / np.sqrt(in_features)

        self.weight = Parameter(
            np.random.randn(
                in_features,
                out_features,
            )
            * scale
        )

        self.bias = Parameter(np.zeros(out_features))

    def forward(
        self,
        x,
    ):

        if not isinstance(
            x,
            TensorValue,
        ):
            x = TensorValue(x)

        weight = self.weight.tensor

        bias = self.bias.tensor

        output = x.matmul(weight) + bias

        return output
