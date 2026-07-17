"""Model checkpoint utilities."""

from __future__ import annotations

import pickle
from pathlib import Path

from nn.core import Module


def save_checkpoint(
    model: Module,
    path: str,
) -> None:
    """
    Save model parameters.
    """

    state = model.state_dict()

    with Path(path).open("wb") as file:
        pickle.dump(
            state,
            file,
        )


def load_checkpoint(
    model: Module,
    path: str,
) -> None:
    """
    Load model parameters.
    """

    with Path(path).open("rb") as file:
        state = pickle.load(file)

    model.load_state_dict(state)
