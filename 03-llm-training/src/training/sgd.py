"""
Stochastic Gradient Descent

SGD updates parameters using gradients computed from
small batches of training data.

The fundamental update remains:

parameter = parameter - learning_rate * gradient
"""

import random


class SGD:
    """
    Simple stochastic gradient descent optimizer.
    """

    def __init__(self, learning_rate=0.01):
        if learning_rate <= 0:
            raise ValueError(
                "learning_rate must be positive"
            )

        self.learning_rate = learning_rate

    def step(self, parameter, gradient):
        """
        Apply one parameter update.
        """

        return parameter - self.learning_rate * gradient

    def create_batches(self, data, batch_size):
        """
        Split data into mini batches.

        Parameters
        ----------
        data : list
            Training examples.

        batch_size : int
            Number of examples per batch.
        """

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive"
            )

        shuffled = list(data)
        random.shuffle(shuffled)

        batches = []

        for index in range(
            0,
            len(shuffled),
            batch_size,
        ):
            batches.append(
                shuffled[index:index + batch_size]
            )

        return batches
