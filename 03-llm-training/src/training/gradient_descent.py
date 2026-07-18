"""
Gradient Descent
================

This module implements the simplest optimization algorithm used in
machine learning.

Mathematics
-----------
Given a parameter W and its gradient dW:

    W_new = W - learning_rate * dW

The gradient points in the direction of greatest increase of the loss.
Subtracting the gradient moves the parameter toward a lower loss.

This implementation is intentionally minimal for educational purposes.
"""


class GradientDescent:
    """
    Basic Gradient Descent optimizer.

    Parameters
    ----------
    learning_rate : float
        Step size used to update parameters.
    """

    def __init__(self, learning_rate: float = 0.01):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        self.learning_rate = learning_rate

    def step(self, parameter: float, gradient: float) -> float:
        """
        Perform one gradient descent update.

        Parameters
        ----------
        parameter : float
            Current parameter value.

        gradient : float
            Gradient of the loss with respect to the parameter.

        Returns
        -------
        float
            Updated parameter.
        """
        return parameter - self.learning_rate * gradient

    def step_many(self, parameters, gradients):
        """
        Update multiple parameters simultaneously.

        Parameters
        ----------
        parameters : list[float]
        gradients : list[float]

        Returns
        -------
        list[float]
            Updated parameters.
        """
        if len(parameters) != len(gradients):
            raise ValueError("parameters and gradients must have equal length")

        return [
            self.step(parameter, gradient)
            for parameter, gradient in zip(parameters, gradients)
        ]
