"""Phase-1 validation lab.

Train a tiny neural network on XOR
using the framework abstractions.
"""

from __future__ import annotations

import numpy as np

from nn import (
    SGD,
    BinaryCrossEntropy,
    DataLoader,
    Dataset,
    Evaluator,
    Linear,
    Sequential,
    Sigmoid,
    Tanh,
    Trainer,
)


class XORDataset(Dataset):
    def __init__(
        self,
        x,
        y,
    ):

        self.x = x
        self.y = y

    def __len__(self):

        return len(self.x)

    def __getitem__(
        self,
        index,
    ):

        return (
            self.x[index],
            self.y[index],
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

    model = Sequential(
        Linear(2, 4),
        Tanh(),
        Linear(4, 1),
        Sigmoid(),
    )

    optimizer = SGD(
        model.parameters(),
        lr=0.1,
    )

    trainer = Trainer(
        model=model,
        loss_fn=BinaryCrossEntropy(),
        optimizer=optimizer,
    )

    dataset = XORDataset(
        x,
        y,
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
    )

    result = trainer.fit(
        loader,
        epochs=1000,
    )

    for i in range(0, 1000, 100):
        print(
            i,
            result.losses[i],
        )

    print("\nPredictions:")

    evaluator = Evaluator(model)

    print(
        "\nAccuracy:",
        evaluator.accuracy(
            x,
            y,
        ),
    )

    print("\nPredictions:")

    print(evaluator.predict(x))


if __name__ == "__main__":
    main()
