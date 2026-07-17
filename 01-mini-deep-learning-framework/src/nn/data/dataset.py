from abc import ABC, abstractmethod


class Dataset(ABC):
    """
    Minimal dataset abstraction.

    A dataset knows:
    - how many samples exist
    - how to retrieve one sample
    """

    @abstractmethod
    def __len__(self):
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index):
        raise NotImplementedError


class TensorDataset(Dataset):
    """
    Dataset backed by tensors or python sequences.

    Example:

        dataset = TensorDataset(
            [[1,2],[3,4]],
            [0,1]
        )
    """

    def __init__(self, *tensors):
        if len(tensors) == 0:
            raise ValueError("TensorDataset requires tensors")

        length = len(tensors[0])

        for tensor in tensors:
            if len(tensor) != length:
                raise ValueError("All tensors must have same first dimension")

        self.tensors = tensors

    def __len__(self):
        return len(self.tensors[0])

    def __getitem__(self, index):
        return tuple(tensor[index] for tensor in self.tensors)
