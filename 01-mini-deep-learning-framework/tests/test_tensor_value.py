import numpy as np

from nn import TensorValue


def test_tensor_add_backward():

    x = TensorValue(np.array([1.0, 2.0]))

    y = x + x

    loss = y.sum()

    loss.backward()

    assert np.allclose(
        x.grad,
        [2.0, 2.0],
    )


def test_matmul_backward():

    x = TensorValue(np.array([[1.0, 2.0]]))

    w = TensorValue(
        np.array(
            [
                [3.0],
                [4.0],
            ]
        )
    )

    y = x.matmul(w)

    loss = y.sum()

    loss.backward()

    assert x.grad.shape == x.shape
    assert w.grad.shape == w.shape
