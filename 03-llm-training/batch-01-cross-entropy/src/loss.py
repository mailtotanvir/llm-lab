"""
Cross Entropy Loss
==================

Educational implementation of softmax + cross entropy from first principles.

Given logits:

    [2.0, 1.0, 0.1]

Softmax converts them into probabilities:

    [0.659, 0.242, 0.099]

If the correct class is index 0:

    Loss = -log(0.659)

This implementation intentionally avoids any deep learning framework.
"""

from __future__ import annotations

import numpy as np


class CrossEntropyLoss:
    """
    Cross Entropy Loss for multi-class classification.

    Inputs
    ------
    logits : (batch_size, num_classes)

    targets : (batch_size,)
        Integer class indices.

    Returns
    -------
    float
        Mean cross entropy over the batch.
    """

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        """
        Numerically stable softmax.

        Softmax(x_i) =
            exp(x_i) / sum(exp(x_j))

        We subtract the maximum logit before exponentiating
        for numerical stability.
        """

        shifted = logits - np.max(logits, axis=1, keepdims=True)

        exp = np.exp(shifted)

        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
    ) -> float:
        """
        Compute average cross entropy loss.

        Parameters
        ----------
        logits:
            Shape (batch_size, num_classes)

        targets:
            Shape (batch_size,)
            Integer labels.
        """

        probabilities = self.softmax(logits)

        batch_size = logits.shape[0]

        correct_probs = probabilities[np.arange(batch_size), targets]

        loss = -np.log(correct_probs + 1e-12)

        return float(np.mean(loss))

    def gradient(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
    ) -> np.ndarray:
        """
        Gradient of softmax-cross-entropy.

        This beautiful result is one reason cross entropy
        is paired with softmax.

            dL/dz = p - y

        where

            p = predicted probabilities
            y = one-hot target vector
        """

        probabilities = self.softmax(logits)

        grad = probabilities.copy()

        grad[np.arange(len(targets)), targets] -= 1.0

        grad /= len(targets)

        return grad


if __name__ == "__main__":
    logits = np.array(
        [
            [2.0, 1.0, 0.1],
            [0.5, 2.5, 0.3],
        ]
    )

    targets = np.array([0, 1])

    loss_fn = CrossEntropyLoss()

    loss = loss_fn.forward(logits, targets)

    gradient = loss_fn.gradient(logits, targets)

    print("Cross Entropy Loss")
    print("------------------")
    print(f"Loss: {loss:.6f}\n")

    print("Gradient")
    print("--------")
    print(gradient)
