"""
Cross Entropy Gradient
======================

This lesson derives and verifies the gradient of the
Softmax + Cross Entropy loss.

Rather than simply memorizing

    dL/dz = softmax(z) - y

we numerically verify that it is correct using finite
difference approximation.

This is a standard technique for checking gradients in
deep learning libraries.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax.
    """

    shifted = logits - np.max(logits)

    exp = np.exp(shifted)

    return exp / np.sum(exp)


def cross_entropy(
    logits: np.ndarray,
    target: int,
) -> float:
    """
    Cross entropy for a single example.
    """

    probs = softmax(logits)

    return float(-np.log(probs[target] + 1e-12))


def analytical_gradient(
    logits: np.ndarray,
    target: int,
) -> np.ndarray:
    """
    Analytical gradient

        dL/dz = p - y
    """

    probs = softmax(logits)

    grad = probs.copy()

    grad[target] -= 1.0

    return grad


def numerical_gradient(
    logits: np.ndarray,
    target: int,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    Estimate gradient using finite differences.

    dL/dx ≈ (f(x+h)-f(x-h)) / 2h
    """

    grad = np.zeros_like(logits)

    for i in range(len(logits)):

        plus = logits.copy()
        minus = logits.copy()

        plus[i] += epsilon
        minus[i] -= epsilon

        loss_plus = cross_entropy(plus, target)
        loss_minus = cross_entropy(minus, target)

        grad[i] = (loss_plus - loss_minus) / (2 * epsilon)

    return grad


def gradient_error(
    analytical: np.ndarray,
    numerical: np.ndarray,
) -> float:
    """
    Maximum absolute difference.
    """

    return float(np.max(np.abs(analytical - numerical)))


if __name__ == "__main__":

    logits = np.array(
        [
            2.0,
            1.0,
            0.1,
        ]
    )

    target = 0

    analytic = analytical_gradient(logits, target)

    numeric = numerical_gradient(logits, target)

    error = gradient_error(
        analytic,
        numeric,
    )

    np.set_printoptions(precision=8)

    print("Logits")
    print(logits)

    print("\nAnalytical Gradient")
    print(analytic)

    print("\nNumerical Gradient")
    print(numeric)

    print("\nMaximum Error")
    print(error)

    if error < 1e-6:
        print("\nGradient check PASSED")
    else:
        print("\nGradient check FAILED")
