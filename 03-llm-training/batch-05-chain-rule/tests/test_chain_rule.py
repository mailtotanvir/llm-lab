import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

sys.path.insert(0, str(SRC))

from chain_rule import (
    ChainRuleExample,
    symbolic_gradient,
)


def compute_backprop_gradient(x: float) -> float:
    model = ChainRuleExample()

    _, cache = model.forward(x)

    gradients = model.backward(cache)

    return gradients["dL/dx"]


def test_single_example():

    x = 2.0

    expected = symbolic_gradient(x)

    actual = compute_backprop_gradient(x)

    assert actual == expected


def test_zero():

    x = 0.0

    assert compute_backprop_gradient(x) == symbolic_gradient(x)


def test_negative_value():

    x = -3.0

    assert compute_backprop_gradient(x) == symbolic_gradient(x)


def test_positive_value():

    x = 5.5

    assert compute_backprop_gradient(x) == symbolic_gradient(x)


def test_many_values():

    values = [
        -10,
        -5,
        -2,
        -1,
        0,
        1,
        2,
        3,
        5,
        10,
    ]

    for x in values:

        assert compute_backprop_gradient(x) == symbolic_gradient(x)


def test_random_values():

    import random

    random.seed(42)

    for _ in range(100):

        x = random.uniform(-100, 100)

        expected = symbolic_gradient(x)

        actual = compute_backprop_gradient(x)

        assert abs(actual - expected) < 1e-12


def test_forward_loss():

    model = ChainRuleExample()

    loss, _ = model.forward(2.0)

    assert loss == 121.0


def test_gradient_positive():

    x = 2.0

    grad = compute_backprop_gradient(x)

    assert grad > 0


def test_gradient_negative():

    x = -5.0

    grad = compute_backprop_gradient(x)

    assert grad < 0


def test_gradient_is_float():

    grad = compute_backprop_gradient(3.0)

    assert isinstance(grad, float)
