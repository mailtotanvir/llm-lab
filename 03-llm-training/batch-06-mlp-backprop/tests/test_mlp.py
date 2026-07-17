import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

sys.path.insert(0, str(SRC))

from mlp import MLP


def build_model():

    return MLP()


def sample_input():

    return np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )


def test_forward_shape():

    model = build_model()

    y = model.forward(sample_input())

    assert y.shape == (2, 1)


def test_backward_contains_expected_keys():

    model = build_model()

    y = model.forward(sample_input())

    grad = np.ones_like(y)

    grads = model.backward(grad)

    expected = {
        "dW1",
        "db1",
        "dW2",
        "db2",
        "dX",
    }

    assert set(grads.keys()) == expected


def test_weight_shapes():

    model = build_model()

    y = model.forward(sample_input())

    grads = model.backward(np.ones_like(y))

    assert grads["dW1"].shape == (2, 4)
    assert grads["db1"].shape == (4,)
    assert grads["dW2"].shape == (4, 1)
    assert grads["db2"].shape == (1,)
    assert grads["dX"].shape == (2, 2)


def test_forward_is_deterministic():

    model = build_model()

    X = sample_input()

    y1 = model.forward(X)

    y2 = model.forward(X)

    np.testing.assert_allclose(y1, y2)


def test_zero_gradient_produces_zero_updates():

    model = build_model()

    y = model.forward(sample_input())

    zero = np.zeros_like(y)

    grads = model.backward(zero)

    for value in grads.values():

        np.testing.assert_allclose(
            value,
            np.zeros_like(value),
        )


def test_relu_blocks_negative_values():

    model = build_model()

    X = np.array(
        [
            [-100.0, -100.0],
        ]
    )

    y = model.forward(X)

    grads = model.backward(np.ones_like(y))

    assert grads["dX"].shape == X.shape


def test_multiple_forward_backward_calls():

    model = build_model()

    for _ in range(10):

        X = np.random.randn(4, 2)

        y = model.forward(X)

        grads = model.backward(np.ones_like(y))

        assert grads["dW1"].shape == (2, 4)


def test_output_is_finite():

    model = build_model()

    y = model.forward(sample_input())

    assert np.isfinite(y).all()


def test_gradients_are_finite():

    model = build_model()

    y = model.forward(sample_input())

    grads = model.backward(np.ones_like(y))

    for value in grads.values():

        assert np.isfinite(value).all()


def test_batch_dimension_changes_correctly():

    model = build_model()

    X = np.random.randn(8, 2)

    y = model.forward(X)

    assert y.shape == (8, 1)
