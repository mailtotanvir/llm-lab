class ResidualConnection:
    """
    Residual connection.

    Computes:

    output = x + F(x)

    where F is another layer.
    """

    def __init__(self, layer):

        self.layer = layer


    def __call__(self, inputs):

        transformed = self.layer(inputs)


        output = []

        for original, updated in zip(
            inputs,
            transformed
        ):

            output.append(
                [
                    a + b
                    for a, b in zip(
                        original,
                        updated
                    )
                ]
            )

        return output
