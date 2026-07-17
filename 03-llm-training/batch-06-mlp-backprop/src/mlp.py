"""
Batch 06

Manual MLP Forward and Backward Pass

Architecture

X
 │
 ▼
Linear 1
 │
 ▼
ReLU
 │
 ▼
Linear 2
 │
 ▼
Output

Every backward computation is implemented manually.

No autograd.
"""

from __future__ import annotations

import numpy as np

from linear import Linear


class ReLU:

    def __init__(self):

        self.mask = None

    def forward(self, x):

        self.mask = x > 0

        return np.maximum(0.0, x)

    def backward(self, grad_output):

        return grad_output * self.mask


class MLP:

    def __init__(self):

        self.fc1 = Linear(
            input_dim=2,
            output_dim=4,
            seed=1,
        )

        self.relu = ReLU()

        self.fc2 = Linear(
            input_dim=4,
            output_dim=1,
            seed=2,
        )

    def forward(self, x):

        z1 = self.fc1.forward(x)

        a1 = self.relu.forward(z1)

        y = self.fc2.forward(a1)

        return y

    def backward(self, grad_output):

        grad = grad_output

        grad, dW2, db2 = self.fc2.backward(grad)

        grad = self.relu.backward(grad)

        grad, dW1, db1 = self.fc1.backward(grad)

        return {
            "dW1": dW1,
            "db1": db1,
            "dW2": dW2,
            "db2": db2,
            "dX": grad,
        }


def example():

    np.set_printoptions(
        precision=5,
        suppress=True,
    )

    model = MLP()

    X = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    output = model.forward(X)

    print("Forward Output")
    print("----------------")
    print(output)

    grad_output = np.ones_like(output)

    grads = model.backward(grad_output)

    print()

    print("Gradient Shapes")
    print("----------------")

    for name, value in grads.items():

        print(f"{name:4s}: {value.shape}")


if __name__ == "__main__":
    example()
