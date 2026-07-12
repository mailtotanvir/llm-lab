"""Phase-1 training example."""

from __future__ import annotations

import numpy as np

from nn import SGD, Linear, MSELoss, Trainer


def main() -> None:

    x = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )

    y = np.array(
        [
            [0.0],
            [1.0],
            [1.0],
            [0.0],
        ]
    )

    model = Linear(2, 1)

    trainer = Trainer(
        model=model,
        loss_fn=MSELoss(),
        optimizer=SGD(model.parameters(), lr=0.1),
    )

    result = trainer.train(
        x=x,
        y=y,
        epochs=10,
    )

    print("Training completed")
    print(f"Epochs : {result.epochs}")
    print(f"Final loss : {result.losses[-1]:.6f}")


if __name__ == "__main__":
    main()
