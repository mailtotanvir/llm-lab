"""
Environment verification.

Checks:

- Python version
- package imports
- basic computations

Run:

python scripts/verify_install.py
"""

from __future__ import annotations

import sys


def main():

    print(
        "Python:",
        sys.version,
    )


    print(
        "\nChecking imports..."
    )


    from primitives.autodiff import Value
    from primitives.matrix import Matrix
    from primitives.probability import softmax
    from primitives.statistics import mean
    from primitives.tensor import Tensor
    from primitives.vector import Vector


    print(
        "All imports successful."
    )


    print(
        "\nRunning sanity checks..."
    )


    vector = Vector([1,2,3])

    assert vector.dot(
        Vector([1,1,1])
    ) == 6


    matrix = Matrix.identity(3)

    assert matrix.shape == (
        3,
        3,
    )


    tensor = Tensor(
        [
            [1,2],
            [3,4],
        ]
    )

    assert tensor.shape == (
        2,
        2,
    )


    assert mean(
        [1,2,3]
    ) == 2


    probabilities = softmax(
        [1,2,3]
    )

    assert abs(
        sum(probabilities)-1
    ) < 1e-12


    x = Value(2)

    y = x*x

    y.backward()

    assert x.grad == 4


    print(
        "\n✓ Installation verified."
    )


if __name__ == "__main__":

    main()