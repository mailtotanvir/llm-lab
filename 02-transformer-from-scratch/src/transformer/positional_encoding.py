import math


class PositionalEncoding:
    """
    Sinusoidal positional encoding.

    Adds information about token position
    to embedding vectors.
    """

    def __init__(self, max_length, embedding_dimension):

        self.max_length = max_length
        self.embedding_dimension = embedding_dimension

        self.encoding = self._create_encoding()


    def _create_encoding(self):

        table = []

        for position in range(self.max_length):

            row = []

            for dimension in range(self.embedding_dimension):

                angle = (
                    position /
                    (10000 ** (
                        (2 * (dimension // 2))
                        / self.embedding_dimension
                    ))
                )

                if dimension % 2 == 0:
                    value = math.sin(angle)

                else:
                    value = math.cos(angle)

                row.append(value)

            table.append(row)

        return table


    def __call__(self, sequence_length):

        return self.encoding[:sequence_length]
