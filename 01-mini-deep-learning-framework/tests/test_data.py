import numpy as np

from nn import DataLoader, Dataset


class ToyDataset(Dataset):
    def __init__(self):

        self.x = np.array(
            [
                [1, 2],
                [3, 4],
                [5, 6],
                [7, 8],
            ]
        )

        self.y = np.array(
            [
                [0],
                [1],
                [0],
                [1],
            ]
        )

    def __len__(self):

        return len(self.x)

    def __getitem__(self, index):

        return (
            self.x[index],
            self.y[index],
        )


def test_dataloader_batches():

    loader = DataLoader(
        ToyDataset(),
        batch_size=2,
    )

    batches = list(loader)

    assert len(batches) == 2
    assert batches[0][0].shape == (2, 2)
    assert batches[0][1].shape == (2, 1)
