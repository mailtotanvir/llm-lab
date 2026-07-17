"""
Chain Rule
==========

Consider the computation graph

        x
        |
        v
      multiply by 3
        |
        v
        +5
        |
        v
      square
        |
        v
       Loss

Forward

    a = 3x
    b = a + 5
    L = b²

Backward

    dL/db
    db/da
    da/dx

Using the chain rule

    dL/dx

=
    dL/db
    ×
    db/da
    ×
    da/dx
"""

from __future__ import annotations


class ChainRuleExample:

    def forward(self, x: float):

        a = 3 * x

        b = a + 5

        loss = b ** 2

        cache = {
            "x": x,
            "a": a,
            "b": b,
            "loss": loss,
        }

        return loss, cache

    def backward(self, cache):

        x = cache["x"]
        a = cache["a"]
        b = cache["b"]

        #
        # Local derivatives
        #

        dloss_db = 2 * b

        db_da = 1

        da_dx = 3

        #
        # Chain Rule
        #

        dloss_da = dloss_db * db_da

        dloss_dx = dloss_da * da_dx

        gradients = {
            "dL/db": dloss_db,
            "db/da": db_da,
            "da/dx": da_dx,
            "dL/da": dloss_da,
            "dL/dx": dloss_dx,
        }

        return gradients


def symbolic_gradient(x: float):

    #
    # L = (3x + 5)^2
    #
    # dL/dx = 2(3x+5)*3
    #

    return 6 * (3 * x + 5)


def example():

    model = ChainRuleExample()

    x = 2.0

    loss, cache = model.forward(x)

    gradients = model.backward(cache)

    symbolic = symbolic_gradient(x)

    print("Forward Pass")
    print("------------")

    print(f"x    = {cache['x']}")
    print(f"a    = {cache['a']}")
    print(f"b    = {cache['b']}")
    print(f"loss = {loss}")

    print()

    print("Backward Pass")
    print("-------------")

    for name, value in gradients.items():
        print(f"{name:8s} = {value}")

    print()

    print("Symbolic dL/dx =", symbolic)

    print("Backprop dL/dx =", gradients["dL/dx"])

    print()

    if abs(symbolic - gradients["dL/dx"]) < 1e-12:
        print("Chain Rule VERIFIED")
    else:
        print("Mismatch detected")


if __name__ == "__main__":
    example()
