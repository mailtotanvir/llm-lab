import numpy as np

from nn import (
    SGD,
    DataLoader,
    Dataset,
    Linear,
    MSELoss,
    Trainer,
)


class ToyDataset(Dataset):
    def __init__(self):

        self.x = np.random.randn(
            20,
            2,
        )

        self.y = np.random.randn(
            20,
            1,
        )

    def __len__(self):

        return len(self.x)

    def __getitem__(self, index):

        return (
            self.x[index],
            self.y[index],
        )


def test_trainer_runs():

    model = Linear(2, 1)

    trainer = Trainer(
        model=model,
        loss_fn=MSELoss(),
        optimizer=SGD(
            model.parameters(),
            lr=0.01,
        ),
    )

    loader = DataLoader(
        ToyDataset(),
        batch_size=5,
    )

    result = trainer.fit(
        loader,
        epochs=5,
    )

    assert result.epochs == 5
    assert len(result.losses) == 5
    assert all(isinstance(loss, float) for loss in result.losses)
