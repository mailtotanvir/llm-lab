"""Sequential model container."""

from __future__ import annotations

from .module import Module


class Sequential(Module):
    """
    Apply modules in sequence.

    Example:

        model = Sequential(
            Linear(2,4),
            Tanh(),
            Linear(4,1),
        )
    """

    def __init__(
        self,
        *modules: Module,
    ) -> None:

        self.modules = list(modules)

    def forward(
        self,
        x,
    ):

        for module in self.modules:
            x = module(x)

        return x

    def parameters(self):

        params = []

        for module in self.modules:
            params.extend(module.parameters())

        return params
