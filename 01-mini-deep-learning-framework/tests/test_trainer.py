import numpy as np

from nn import SGD, Linear, MSELoss, Trainer


def test_trainer_runs():
    model = Linear(2, 1)

    loss_fn = MSELoss()

    optimizer = SGD(model.parameters(), lr=0.01)

    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
    )

    x = np.random.randn(10, 2)
    y = np.random.randn(10, 1)

    result = trainer.train(
        x=x,
        y=y,
        epochs=5,
    )

    assert result.epochs == 5
    assert len(result.losses) == 5
    assert all(isinstance(loss, float) for loss in result.losses)
