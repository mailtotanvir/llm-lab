"""Tensor-valued automatic differentiation."""

from __future__ import annotations

from typing import Callable

import numpy as np


class TensorValue:
    def __init__(
        self,
        data,
        _children=(),
        _op="",
    ) -> None:

        self.data = np.asarray(
            data,
            dtype=float,
        )

        self.grad = np.zeros_like(self.data)

        self._prev = set(_children)

        self._op = _op

        self._backward: Callable[[], None] = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"TensorValue(shape={self.shape})"

    def _match_shape(
        self,
        grad,
        shape,
    ):

        while len(grad.shape) > len(shape):
            grad = grad.sum(axis=0)

        for axis, size in enumerate(shape):
            if size == 1:
                grad = grad.sum(
                    axis=axis,
                    keepdims=True,
                )

        return grad

    def __add__(self, other):

        other = other if isinstance(other, TensorValue) else TensorValue(other)

        out = TensorValue(
            self.data + other.data,
            (self, other),
            "+",
        )

        def backward():

            self.grad += self._match_shape(
                out.grad,
                self.shape,
            )

            other.grad += self._match_shape(
                out.grad,
                other.shape,
            )

        out._backward = backward

        return out

    def __neg__(self):

        return self * -1

    def __sub__(self, other):

        return self + (-other)

    def __rsub__(self, other):

        return (-self) + other

    def __mul__(self, other):

        other = other if isinstance(other, TensorValue) else TensorValue(other)

        out = TensorValue(
            self.data * other.data,
            (self, other),
            "*",
        )

        def backward():

            self.grad += self._match_shape(
                other.data * out.grad,
                self.shape,
            )

            other.grad += other._match_shape(
                self.data * out.grad,
                other.shape,
            )

        out._backward = backward

        return out

    def __pow__(self, power):

        out = TensorValue(
            self.data**power,
            (self,),
            "**",
        )

        def backward():

            self.grad += power * self.data ** (power - 1) * out.grad

        out._backward = backward

        return out

    def matmul(self, other):

        out = TensorValue(
            self.data @ other.data,
            (self, other),
            "@",
        )

        def backward():

            self.grad += out.grad @ other.data.T

            other.grad += self.data.T @ out.grad

        out._backward = backward

        return out

    def log(self):

        out = TensorValue(
            np.log(self.data),
            (self,),
            "log",
        )

        def backward():

            self.grad += out.grad / self.data

        out._backward = backward

        return out

    def tanh(self):
        """Hyperbolic tangent activation."""

        output = TensorValue(
            np.tanh(self.data),
            _children=(self,),
            _op="tanh",
        )

        def _backward():

            self.grad += (1 - output.data**2) * output.grad

        output._backward = _backward

        return output

    def sum(self):

        out = TensorValue(
            np.array(self.data.sum()),
            (self,),
            "sum",
        )

        def backward():

            self.grad += np.ones_like(self.data) * out.grad

        out._backward = backward

        return out

    def mean(self):

        out = TensorValue(
            np.array(self.data.mean()),
            (self,),
            "mean",
        )

        def backward():

            self.grad += np.ones_like(self.data) / self.data.size * out.grad

        out._backward = backward

        return out

    def item(self):
        return float(self.data)

    def __float__(self):
        return self.item()

    def __gt__(self, other):
        return bool(np.all(self.data > other))

    def __eq__(self, other):
        if isinstance(other, TensorValue):
            return np.allclose(
                self.data,
                other.data,
            )

        return np.allclose(
            self.data,
            other,
        )

    __hash__ = object.__hash__

    def backward(self):

        topology = []

        visited = set()

        def build(node):

            if node not in visited:
                visited.add(node)

                for parent in node._prev:
                    build(parent)

                topology.append(node)

        build(self)

        self.grad = np.ones_like(self.data)

        for node in reversed(topology):
            node._backward()
