import numpy as np

from nn import BinaryCrossEntropy, MSELoss


def test_mse_loss_zero():
    loss = MSELoss()

    pred = np.array([1.0, 2.0, 3.0])
    target = np.array([1.0, 2.0, 3.0])

    assert loss(pred, target) == 0.0


def test_bce_loss():
    loss = BinaryCrossEntropy()

    pred = np.array([0.9, 0.1])
    target = np.array([1.0, 0.0])

    assert loss(pred, target) > 0.0
