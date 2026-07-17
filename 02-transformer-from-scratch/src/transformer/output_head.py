import random

from .attention import matrix_multiply


class OutputHead:
    """
    Projects transformer representations
    into vocabulary logits.

    Input:

    sequence_length x embedding_dimension


    Output:

    sequence_length x vocabulary_size
    """

    def __init__(
        self,
        embedding_dimension,
        vocabulary_size
    ):

        self.weights = [
            [
                random.uniform(-0.1, 0.1)
                for _ in range(vocabulary_size)
            ]
            for _ in range(embedding_dimension)
        ]


    def __call__(self, inputs):

        return matrix_multiply(
            inputs,
            self.weights
        )
