"""Training utilities."""

from __future__ import annotations

from dataclasses import dataclass

from nn.core import Module
from nn.data import DataLoader
from nn.losses import Loss
from nn.optim import Optimizer


@dataclass
class TrainingResult:
    """Summary of training."""

    epochs: int
    losses: list[float]


class Trainer:
    """Generic neural network trainer."""

    def __init__(
        self,
        model: Module,
        loss_fn: Loss,
        optimizer: Optimizer,
    ) -> None:

        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int,
    ) -> TrainingResult:

        losses: list[float] = []

        self.model.train()

        for _ in range(epochs):
            epoch_losses = []

            for x, y in dataloader:
                self.optimizer.zero_grad()

                prediction = self.model(x)

                loss = self.loss_fn(
                    prediction,
                    y,
                )

                loss.backward()

                for parameter in self.model.parameters():
                    parameter.sync_grad()

                self.optimizer.step()

                for parameter in self.model.parameters():
                    parameter.tensor.data = parameter.data.copy()

                epoch_losses.append(float(loss.data))

            losses.append(sum(epoch_losses) / len(epoch_losses))

        return TrainingResult(
            epochs=epochs,
            losses=losses,
        )
