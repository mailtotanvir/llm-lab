import numpy as np

from nn import Linear


def test_linear_output_shape():
    layer = Linear(4, 3)

    x = np.random.randn(5, 4)

    y = layer(x)

    assert y.shape == (5, 3)


def test_linear_has_two_parameters():
    layer = Linear(2, 5)

    params = list(layer.parameters())

    assert len(params) == 2
