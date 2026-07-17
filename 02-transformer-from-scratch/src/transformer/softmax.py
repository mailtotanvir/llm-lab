import math


def softmax(values):
    """
    Convert a list of values into probabilities.

    Formula:

    exp(x_i) / sum(exp(x))
    """

    exponentials = [
        math.exp(value)
        for value in values
    ]

    total = sum(exponentials)

    return [
        value / total
        for value in exponentials
    ]
