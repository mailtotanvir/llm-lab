import numpy as np

from nn import ReLU, Sigmoid, Tanh


def test_relu():
    relu = ReLU()

    x = np.array([-2.0, 0.0, 3.0])

    y = relu(x)

    assert np.allclose(y, [0.0, 0.0, 3.0])


def test_sigmoid():
    s = Sigmoid()

    y = s(np.array([0.0]))

    assert np.allclose(y, 0.5)


def test_tanh():
    t = Tanh()

    y = t(np.array([0.0]))

    assert np.allclose(y, 0.0)
