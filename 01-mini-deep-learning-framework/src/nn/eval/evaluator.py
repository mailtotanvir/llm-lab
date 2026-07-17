"""Model evaluation utilities."""

from __future__ import annotations

import numpy as np

from nn.core import Module, TensorValue


class Evaluator:
    """
    Inference helper.

    No gradients.
    No optimizer.
    Only forward computation.
    """

    def __init__(
        self,
        model: Module,
    ) -> None:

        self.model = model

    def predict(
        self,
        x: np.ndarray,
    ) -> np.ndarray:

        self.model.eval()

        output = self.model(TensorValue(x))

        return output.data

    def accuracy(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> float:

        predictions = self.predict(x)

        labels = (predictions > 0.5).astype(int)

        return float(np.mean(labels == y))

    def evaluate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        metric: str = "accuracy",
    ) -> float:
        """
        Evaluate model on a dataset.

        Currently supports:
        - accuracy
        """

        if metric == "accuracy":
            return self.accuracy(
                x,
                y,
            )

        raise ValueError(f"Unknown metric: {metric}")
