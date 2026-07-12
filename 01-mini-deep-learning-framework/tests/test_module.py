import numpy as np

from nn import Module, Parameter


class Dummy(Module):
    def __init__(self):
        self.weight = Parameter(np.ones((2, 2)))
        self.bias = Parameter(np.zeros(2))

    def forward(self, x):
        return x


def test_module_collects_parameters():
    model = Dummy()

    params = list(model.parameters())

    assert len(params) == 2


def test_module_zero_grad():
    model = Dummy()

    for p in model.parameters():
        p.grad[...] = 3.14

    model.zero_grad()

    for p in model.parameters():
        assert np.allclose(p.grad, 0.0)


def test_train_eval_modes():
    model = Dummy()

    model.train()
    assert model.training is True

    model.eval()
    assert model.training is False
