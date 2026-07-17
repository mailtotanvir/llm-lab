import numpy as np

from nn import (
    Linear,
    load_checkpoint,
    save_checkpoint,
)


def test_checkpoint_roundtrip(tmp_path):

    model = Linear(
        2,
        1,
    )

    original = model.weight.data.copy()

    path = tmp_path / "model.pkl"

    save_checkpoint(
        model,
        str(path),
    )

    model.weight.data[:] = 0

    load_checkpoint(
        model,
        str(path),
    )

    assert np.allclose(
        model.weight.data,
        original,
    )
