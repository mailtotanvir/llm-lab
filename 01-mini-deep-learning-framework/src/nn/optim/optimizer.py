"""Optimization algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from nn.core import Parameter


class Optimizer(ABC):
    """Base optimizer."""

    def __init__(self, parameters: Iterable[Parameter]):
        self.parameters = list(parameters)

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()

    @abstractmethod
    def step(self) -> None:
        pass


class SGD(Optimizer):
    """Stochastic Gradient Descent."""

    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float = 0.01,
    ):
        super().__init__(parameters)
        self.lr = lr

    def step(self) -> None:
        for parameter in self.parameters:
            if not parameter.requires_grad:
                continue

            parameter.data -= self.lr * parameter.grad
