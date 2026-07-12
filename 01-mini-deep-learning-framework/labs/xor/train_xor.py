"""Phase-1 validation lab.

Train a tiny neural network on XOR.
"""

from __future__ import annotations

import numpy as np

from nn import (
    SGD,
    BinaryCrossEntropy,
    Linear,
    Sigmoid,
    Tanh,
    TensorValue,
)


def main():

    np.random.seed(42)

    x = np.array(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ],
        dtype=float,
    )

    y = np.array(
        [
            [0],
            [1],
            [1],
            [0],
        ],
        dtype=float,
    )

    layer1 = Linear(
        2,
        4,
    )

    activation = Tanh()

    layer2 = Linear(
        4,
        1,
    )

    output_activation = Sigmoid()

    parameters = [
        *layer1.parameters(),
        *layer2.parameters(),
    ]

    optimizer = SGD(
        parameters,
        lr=0.1,
    )

    loss_fn = BinaryCrossEntropy()

    for epoch in range(1000):
        optimizer.zero_grad()

        prediction = layer2(activation(layer1(TensorValue(x))))

        prediction = output_activation(prediction)

        loss = loss_fn(
            prediction,
            y,
        )

        loss.backward()

        for parameter in parameters:
            parameter.sync_grad()

        optimizer.step()

        for parameter in parameters:
            parameter.tensor.data = parameter.data.copy()

        if epoch % 100 == 0:
            print(
                epoch,
                float(loss.data),
            )

    print("\nPredictions:")

    final = layer2(activation(layer1(TensorValue(x))))

    final = output_activation(final)

    print(final.data)


if __name__ == "__main__":
    main()
