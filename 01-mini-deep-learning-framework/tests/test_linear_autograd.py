import numpy as np

from nn import Linear, TensorValue


def test_linear_backward_reaches_graph():

    layer = Linear(
        2,
        1,
    )

    x = TensorValue(np.array([[1.0, 2.0]]))

    y = layer(x)

    loss = y.sum()

    loss.backward()

    assert x.grad.shape == (
        1,
        2,
    )

    assert layer.weight.data.shape == (
        2,
        1,
    )
