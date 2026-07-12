"""Loss functions."""

from __future__ import annotations

import numpy as np

from ..core import TensorValue


class Loss:
    """Base loss class."""

    def __call__(
        self,
        prediction,
        target,
    ):
        return self.forward(
            prediction,
            target,
        )

    def forward(
        self,
        prediction,
        target,
    ):
        raise NotImplementedError


class MSELoss(Loss):
    """
    Mean squared error.

    L = mean((prediction-target)^2)
    """

    def forward(
        self,
        prediction,
        target,
    ):

        if not isinstance(
            prediction,
            TensorValue,
        ):
            prediction = TensorValue(prediction)

        if not isinstance(
            target,
            TensorValue,
        ):
            target = TensorValue(
                np.asarray(
                    target,
                    dtype=float,
                )
            )

        error = prediction - target

        squared = error**2

        return squared.mean()


class BinaryCrossEntropy(Loss):
    """Binary cross entropy loss."""

    def forward(
        self,
        prediction,
        target,
    ):

        if not isinstance(
            prediction,
            TensorValue,
        ):
            prediction = TensorValue(prediction)

        if not isinstance(
            target,
            TensorValue,
        ):
            target = TensorValue(
                np.asarray(
                    target,
                    dtype=float,
                )
            )

        eps = 1e-8

        loss = (
            target * (prediction + eps).log()
            + (1 - target) * (1 - prediction + eps).log()
        )

        result = -loss.mean()

        return result
