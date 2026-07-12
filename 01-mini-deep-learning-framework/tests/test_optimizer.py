import numpy as np

from nn import SGD, Parameter


def test_sgd_step():
    p = Parameter(np.array([1.0]))

    p.grad[...] = 0.5

    opt = SGD([p], lr=0.1)

    opt.step()

    assert np.allclose(p.data, [0.95])


def test_zero_grad():
    p = Parameter(np.array([1.0]))

    p.grad[...] = 5.0

    SGD([p]).zero_grad()

    assert np.allclose(p.grad, 0.0)
