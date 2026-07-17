"""Base neural network module."""

from __future__ import annotations

from typing import Any

from .parameter import Parameter


class Module:
    """
    Base class for neural network modules.

    Tracks:
    - parameters
    - child modules
    - training mode
    """

    def _ensure_initialized(self) -> None:

        if not hasattr(self, "_parameters"):
            self._parameters = {}

        if not hasattr(self, "_modules"):
            self._modules = {}

        if not hasattr(self, "training"):
            object.__setattr__(
                self,
                "training",
                True,
            )

    def __setattr__(
        self,
        name: str,
        value: Any,
    ) -> None:

        if name.startswith("_"):
            object.__setattr__(
                self,
                name,
                value,
            )

            return

        self._ensure_initialized()

        if isinstance(value, Parameter):
            self._parameters[name] = value

        elif isinstance(value, Module):
            self._modules[name] = value

        object.__setattr__(
            self,
            name,
            value,
        )

    def parameters(self):

        self._ensure_initialized()

        params = []

        params.extend(self._parameters.values())

        for module in self._modules.values():
            params.extend(module.parameters())

        return params

    def zero_grad(self):

        for parameter in self.parameters():
            if parameter.grad is not None:
                parameter.grad[...] = 0.0

    def state_dict(self):
        """
        Return serializable model weights.
        """

        state = {}

        for name, parameter in self._parameters.items():
            state[name] = parameter.data.copy()

        for name, module in self._modules.items():
            child_state = module.state_dict()

            for key, value in child_state.items():
                state[f"{name}.{key}"] = value

        return state

    def load_state_dict(
        self,
        state,
    ):
        """
        Restore model weights.
        """

        for name, parameter in self._parameters.items():
            parameter.data[...] = state[name]

        for name, module in self._modules.items():
            prefix = f"{name}."

            child_state = {
                key[len(prefix) :]: value
                for key, value in state.items()
                if key.startswith(prefix)
            }

            module.load_state_dict(child_state)

    def train(self):

        self.training = True

        for module in self._modules.values():
            module.train()

    def eval(self):

        self.training = False

        for module in self._modules.values():
            module.eval()

    def __call__(
        self,
        *args,
        **kwargs,
    ):

        return self.forward(
            *args,
            **kwargs,
        )

    def forward(
        self,
        *args,
        **kwargs,
    ):

        raise NotImplementedError
