"""
Train a linear model using mini-batch SGD.

Goal:

    y = 3x + 2

Model:

    prediction = wx + b

Learning:

    forward
    loss
    gradients
    SGD update
"""

import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.sgd import SGD


def mean_squared_error(predictions, targets):
    errors = [
        prediction - target
        for prediction, target in zip(
            predictions,
            targets,
        )
    ]

    return sum(
        error ** 2
        for error in errors
    ) / len(errors)


def compute_gradients(x_values, predictions, targets):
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

    data = [
        (x, 3 * x + 2)
        for x in range(1, 21)
    ]

    random.seed(42)

    w = 0.0
    b = 0.0

    optimizer = SGD(
        learning_rate=0.001,
    )

    epochs = 2000

    batch_size = 10

    for epoch in range(epochs):

        batches = optimizer.create_batches(
            data,
            batch_size,
        )

        epoch_loss = 0.0

        for batch in batches:

            x_values = [
                item[0]
                for item in batch
            ]

            targets = [
                item[1]
                for item in batch
            ]

            predictions = [
                w * x + b
                for x in x_values
            ]

            loss = mean_squared_error(
                predictions,
                targets,
            )

            epoch_loss += loss

            dw, db = compute_gradients(
                x_values,
                predictions,
                targets,
            )

            w = optimizer.step(
                w,
                dw,
            )

            b = optimizer.step(
                b,
                db,
            )

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Loss {epoch_loss:.6f} | "
                f"w={w:.4f} b={b:.4f}"
            )

    print()
    print("Final parameters:")
    print(f"w = {w:.4f}")
    print(f"b = {b:.4f}")


if __name__ == "__main__":
    train()
