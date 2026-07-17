from nn.data import DataLoader, TensorDataset


def test_tensor_dataset():
    dataset = TensorDataset(
        [1, 2, 3],
        [10, 20, 30],
    )

    assert len(dataset) == 3
    assert dataset[1] == (2, 20)


def test_dataloader_batches():
    dataset = TensorDataset(
        [1, 2, 3, 4, 5],
        [10, 20, 30, 40, 50],
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
    )

    batches = list(loader)

    assert len(batches) == 3

    assert batches[0] == (
        [1, 2],
        [10, 20],
    )


def test_shuffle_runs():
    dataset = TensorDataset(
        [1, 2, 3],
        [4, 5, 6],
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
    )

    assert len(list(loader)) == 3
