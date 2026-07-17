import random

from .attention import matrix_multiply


class FeedForwardNetwork:
    """
    Transformer Feed Forward Network.

    Structure:

    Linear
       |
    ReLU
       |
    Linear
    """

    def __init__(
        self,
        embedding_dimension,
        hidden_dimension
    ):

        self.embedding_dimension = embedding_dimension

        self.hidden_dimension = hidden_dimension


        self.w1 = self._random_matrix(
            embedding_dimension,
            hidden_dimension
        )


        self.w2 = self._random_matrix(
            hidden_dimension,
            embedding_dimension
        )


    def _random_matrix(
        self,
        rows,
        columns
    ):

        return [
            [
                random.uniform(-0.1, 0.1)
                for _ in range(columns)
            ]
            for _ in range(rows)
        ]


    def _relu(self, value):

        return max(
            0,
            value
        )


    def __call__(self, inputs):

        hidden = matrix_multiply(
            inputs,
            self.w1
        )


        activated = [
            [
                self._relu(value)
                for value in row
            ]
            for row in hidden
        ]


        output = matrix_multiply(
            activated,
            self.w2
        )


        return output
