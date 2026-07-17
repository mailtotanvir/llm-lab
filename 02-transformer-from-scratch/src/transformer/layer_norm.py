import math


class LayerNorm:
    """
    Layer Normalization.

    Normalizes each token vector independently.

    Formula:

    (x - mean) / sqrt(variance + epsilon)
    """

    def __init__(
        self,
        epsilon=1e-5
    ):

        self.epsilon = epsilon


    def __call__(self, inputs):

        output = []

        for vector in inputs:

            mean = sum(vector) / len(vector)


            variance = sum(
                (value - mean) ** 2
                for value in vector
            ) / len(vector)


            normalized = [
                (value - mean)
                /
                math.sqrt(
                    variance + self.epsilon
                )
                for value in vector
            ]


            output.append(
                normalized
            )


        return output
