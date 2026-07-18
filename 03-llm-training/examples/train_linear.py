"""
First learning experiment.

Learn:

    y = 3x + 2

using:

    y_prediction = wx + b

and pure gradient descent.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.gradient_descent import GradientDescent


def mean_squared_error(predictions, targets):
    errors = [
        prediction - target
        for prediction, target in zip(predictions, targets)
    ]

    return sum(error ** 2 for error in errors) / len(errors)


def compute_gradients(x_values, predictions, targets):
    """
    Compute gradients for:

        y = wx + b

    dL/dw
    dL/db
    """

    n = len(x_values)

    dw = sum(
        2 * (prediction - target) * x
        for x, prediction, target in zip(
            x_values,
            predictions,
            targets,
        )
    ) / n

    db = sum(
        2 * (prediction - target)
        for prediction, target in zip(
            predictions,
            targets,
        )
    ) / n

    return dw, db


def train():

    x_values = [1, 2, 3, 4, 5]
    targets = [5, 8, 11, 14, 17]

    w = 0.0
    b = 0.0

    optimizer = GradientDescent(
        learning_rate=0.01
    )

    for epoch in range(200):

        predictions = [
            w * x + b
            for x in x_values
        ]

        loss = mean_squared_error(
            predictions,
            targets,
        )

        dw, db = compute_gradients(
            x_values,
            predictions,
            targets,
        )

        w = optimizer.step(w, dw)
        b = optimizer.step(b, db)

        if epoch % 20 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Loss {loss:.6f} | "
                f"w={w:.4f} b={b:.4f}"
            )

    print()
    print("Final parameters:")
    print(f"w = {w:.4f}")
    print(f"b = {b:.4f}")


if __name__ == "__main__":
    train()
