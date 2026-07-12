"""Composable neural network module."""

from __future__ import annotations

from typing import Iterator

from .parameter import Parameter


class Module:
    """Base class for neural network modules."""

    training: bool = True

    def parameters(self) -> Iterator[Parameter]:
        for _, parameter in self.named_parameters():
            yield parameter

    def named_parameters(
        self,
        prefix: str = "",
    ) -> Iterator[tuple[str, Parameter]]:

        for name, value in self.__dict__.items():
            full_name = f"{prefix}.{name}" if prefix else name

            if isinstance(value, Parameter):
                yield full_name, value

            elif isinstance(value, Module):
                yield from value.named_parameters(full_name)

            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    item_name = f"{full_name}.{i}"

                    if isinstance(item, Parameter):
                        yield item_name, item

                    elif isinstance(item, Module):
                        yield from item.named_parameters(item_name)

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.zero_grad()

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError
