import random
import math

from .attention import (
    matrix_multiply,
    transpose,
)
from .softmax import softmax


class SelfAttention:
    """
    Single-head self attention.

    Input:

    sequence_length x embedding_dimension


    Output:

    sequence_length x embedding_dimension
    """

    def __init__(self, embedding_dimension):

        self.embedding_dimension = embedding_dimension

        self.query_weights = self._random_matrix()

        self.key_weights = self._random_matrix()

        self.value_weights = self._random_matrix()


    def _random_matrix(self):

        return [
            [
                random.uniform(-0.1, 0.1)
                for _ in range(self.embedding_dimension)
            ]
            for _ in range(self.embedding_dimension)
        ]


    def _linear(self, inputs, weights):

        return matrix_multiply(
            inputs,
            weights
        )


    def __call__(self, inputs):

        queries = self._linear(
            inputs,
            self.query_weights
        )

        keys = self._linear(
            inputs,
            self.key_weights
        )

        values = self._linear(
            inputs,
            self.value_weights
        )


        scores = matrix_multiply(
            queries,
            transpose(keys)
        )


        scaled_scores = [
            [
                value / math.sqrt(
                    self.embedding_dimension
                )
                for value in row
            ]
            for row in scores
        ]


        attention_weights = [
            softmax(row)
            for row in scaled_scores
        ]


        output = matrix_multiply(
            attention_weights,
            values
        )


        return output
