import random


class Embedding:
    """
    Simple embedding lookup table.

    Converts token ids into dense vectors.

    Shape:

    vocabulary_size x embedding_dimension
    """

    def __init__(self, vocabulary_size, embedding_dimension):

        self.vocabulary_size = vocabulary_size
        self.embedding_dimension = embedding_dimension

        self.weights = [
            [
                random.uniform(-0.1, 0.1)
                for _ in range(embedding_dimension)
            ]
            for _ in range(vocabulary_size)
        ]


    def __call__(self, token_ids):

        return [
            self.weights[token_id]
            for token_id in token_ids
        ]
