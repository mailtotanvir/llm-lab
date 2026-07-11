"""
autodiff.py
===========

A tiny automatic differentiation engine.

Goal:

Understand how PyTorch computes gradients.

Core idea:

Forward pass:

    y = f(x)


Backward pass:

    dy/dx


Uses:

- computational graph
- chain rule
- reverse mode differentiation
"""

from __future__ import annotations


class Value:

    def __init__(
        self,
        data: float,
        children=(),
        operation="",
    ):

        self.data = float(data)

        self.grad = 0.0

        self._children = set(children)

        self._operation = operation

        self._backward = lambda: None


    def __repr__(self):

        return (
            f"Value(data={self.data}, "
            f"grad={self.grad})"
        )


    def __add__(
        self,
        other,
    ):

        other = (
            other
            if isinstance(other, Value)
            else Value(other)
        )

        out = Value(
            self.data + other.data,
            (self,other),
            "+"
        )


        def backward():

            self.grad += out.grad

            other.grad += out.grad


        out._backward = backward

        return out


    def __mul__(
        self,
        other,
    ):

        other = (
            other
            if isinstance(other, Value)
            else Value(other)
        )

        out = Value(
            self.data * other.data,
            (self,other),
            "*"
        )


        def backward():

            self.grad += (
                other.data *
                out.grad
            )

            other.grad += (
                self.data *
                out.grad
            )


        out._backward = backward

        return out


    def backward(self):

        topology=[]

        visited=set()


        def build(node):

            if node not in visited:

                visited.add(node)

                for child in node._children:

                    build(child)

                topology.append(node)


        build(self)


        self.grad=1.0


        for node in reversed(topology):

            node._backward()