"""Training utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nn.core import Module
from nn.losses import Loss
from nn.optim import Optimizer


@dataclass
class TrainingResult:
    """Summary of a training run."""

    epochs: int
    losses: list[float]


class Trainer:
    """Simple training loop."""

    def __init__(
        self,
        model: Module,
        loss_fn: Loss,
        optimizer: Optimizer,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def train(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int,
    ) -> TrainingResult:
        """Run a training loop.

        NOTE:
        Backpropagation is intentionally omitted in Phase-1.
        This trainer currently demonstrates the orchestration
        of a training loop. Automatic differentiation will be
        integrated in a later phase.
        """

        losses: list[float] = []

        self.model.train()

        for _ in range(epochs):
            prediction = self.model(x)

            loss = self.loss_fn(prediction, y)

            losses.append(float(loss.data))

            self.optimizer.zero_grad()

            loss.backward()

            for parameter in self.model.parameters():
                parameter.sync_grad()

            self.optimizer.step()

            for parameter in self.model.parameters():
                if parameter.tensor is not None:
                    parameter.tensor.data = parameter.data.copy()

            #
            # Future phase:
            #

        return TrainingResult(
            epochs=epochs,
            losses=losses,
        )
