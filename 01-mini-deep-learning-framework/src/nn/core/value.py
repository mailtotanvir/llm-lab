"""Minimal reverse-mode automatic differentiation engine."""

from __future__ import annotations

import math


class Value:
    """
    Scalar value supporting automatic differentiation.

    Each Value stores:
    - numerical data
    - gradient
    - parent nodes
    - local backward function
    """

    def __init__(
        self,
        data: float,
        _children: tuple[Value, ...] = (),
        _op: str = "",
    ) -> None:

        self.data = float(data)
        self.grad = 0.0

        self._prev = set(_children)
        self._op = _op

        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data}, grad={self.grad})"

    # ---------------------------------------------------------
    # Operations
    # ---------------------------------------------------------

    def __add__(
        self,
        other: Value | float,
    ) -> Value:

        other = other if isinstance(other, Value) else Value(other)

        out = Value(self.data + other.data, (self, other), "+")

        def backward():

            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward

        return out

    def __mul__(
        self,
        other: Value | float,
    ) -> Value:

        other = other if isinstance(other, Value) else Value(other)

        out = Value(self.data * other.data, (self, other), "*")

        def backward():

            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward

        return out

    def __pow__(
        self,
        exponent: float,
    ) -> Value:

        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def backward():

            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = backward

        return out

    def __neg__(self):

        return self * -1

    def __sub__(
        self,
        other,
    ):

        return self + (-other)

    def __radd__(
        self,
        other,
    ):

        return self + other

    def __rmul__(
        self,
        other,
    ):

        return self * other

    # ---------------------------------------------------------
    # Elementary functions
    # ---------------------------------------------------------

    def exp(self):

        out = Value(math.exp(self.data), (self,), "exp")

        def backward():

            self.grad += out.data * out.grad

        out._backward = backward

        return out

    def tanh(self):

        t = math.tanh(self.data)

        out = Value(t, (self,), "tanh")

        def backward():

            self.grad += (1 - t * t) * out.grad

        out._backward = backward

        return out

    # ---------------------------------------------------------
    # Backpropagation
    # ---------------------------------------------------------

    def backward(self):

        topology = []
        visited = set()

        def build(v):

            if v not in visited:
                visited.add(v)

                for child in v._prev:
                    build(child)

                topology.append(v)

        build(self)

        self.grad = 1.0

        for node in reversed(topology):
            node._backward()
