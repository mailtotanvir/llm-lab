"""Mini DataLoader with TensorValue collation."""

from __future__ import annotations

import random

import numpy as np

from nn.core.tensor_value import TensorValue


def default_collate(samples):
    """
    Convert

        [(x1,y1),
         (x2,y2)]

    into

        (
            TensorValue([[...],[...]]),
            TensorValue([[...],[...]])
        )
    """

    columns = list(zip(*samples))

    batch = []

    for column in columns:
        values = []

        for item in column:
            if isinstance(item, TensorValue):
                values.append(item.data)
            else:
                values.append(np.asarray(item, dtype=float))

        batch.append(TensorValue(np.stack(values, axis=0)))

    return tuple(batch)


class DataLoader:
    def __init__(
        self,
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.collate_fn = collate_fn or default_collate

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):

        indices = list(range(len(self.dataset)))

        if self.shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]

            samples = [self.dataset[i] for i in batch_indices]

            yield self.collate_fn(samples)
