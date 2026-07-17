import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

sys.path.insert(0, str(SRC))

from gradient import (
    analytical_gradient,
    cross_entropy,
    gradient_error,
    numerical_gradient,
    softmax,
)


def test_softmax_is_probability_distribution():
    logits = np.array([2.0, 1.0, 0.1])

    probs = softmax(logits)

    assert np.isclose(np.sum(probs), 1.0)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_cross_entropy_positive():
    logits = np.array([2.0, 1.0, 0.1])

    loss = cross_entropy(logits, target=0)

    assert loss > 0.0


def test_gradient_shape():
    logits = np.array([2.0, 1.0, 0.1])

    grad = analytical_gradient(logits, target=0)

    assert grad.shape == logits.shape


def test_gradient_matches_numerical():
    logits = np.array([2.0, 1.0, 0.1])

    analytical = analytical_gradient(logits, target=0)

    numerical = numerical_gradient(logits, target=0)

    error = gradient_error(
        analytical,
        numerical,
    )

    assert error < 1e-6


def test_gradient_sums_to_zero():
    """
    Since

        grad = p - y

    and

        sum(p) = 1
        sum(y) = 1

    the gradient should always sum to zero.
    """

    logits = np.array([2.0, 1.0, 0.1])

    grad = analytical_gradient(logits, target=0)

    assert np.isclose(np.sum(grad), 0.0)


def test_correct_class_gradient_negative():
    """
    The correct class should receive a negative gradient,
    encouraging its logit to increase during optimization.
    """

    logits = np.array([2.0, 1.0, 0.1])

    grad = analytical_gradient(logits, target=0)

    assert grad[0] < 0.0


def test_incorrect_class_gradients_positive():
    """
    Incorrect classes should receive positive gradients,
    encouraging their logits to decrease.
    """

    logits = np.array([2.0, 1.0, 0.1])

    grad = analytical_gradient(logits, target=0)

    assert grad[1] > 0.0
    assert grad[2] > 0.0


def test_perfect_prediction_has_small_loss():
    logits = np.array([20.0, -10.0, -10.0])

    loss = cross_entropy(logits, target=0)

    assert loss < 1e-6


def test_bad_prediction_has_large_loss():
    logits = np.array([-10.0, 20.0, -10.0])

    loss = cross_entropy(logits, target=0)

    assert loss > 10.0


def test_multiple_gradient_checks():
    rng = np.random.default_rng(42)

    for _ in range(20):

        logits = rng.normal(size=6)

        target = rng.integers(0, 6)

        analytical = analytical_gradient(
            logits,
            target,
        )

        numerical = numerical_gradient(
            logits,
            target,
        )

        error = gradient_error(
            analytical,
            numerical,
        )

        assert error < 1e-6
