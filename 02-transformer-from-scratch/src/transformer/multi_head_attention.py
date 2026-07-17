from .self_attention import SelfAttention
from .attention import matrix_multiply


class MultiHeadAttention:
    """
    Multiple independent self-attention heads.

    Each head learns different relationships.
    """

    def __init__(
        self,
        embedding_dimension,
        number_of_heads
    ):

        if embedding_dimension % number_of_heads != 0:
            raise ValueError(
                "Embedding dimension must divide evenly by heads"
            )


        self.embedding_dimension = embedding_dimension

        self.number_of_heads = number_of_heads


        self.head_dimension = (
            embedding_dimension //
            number_of_heads
        )


        self.heads = [
            SelfAttention(
                self.head_dimension
            )
            for _ in range(number_of_heads)
        ]


        self.output_projection = [
            [
                1.0 if i == j else 0.0
                for j in range(embedding_dimension)
            ]
            for i in range(embedding_dimension)
        ]


    def _split_heads(self, inputs):

        split = []

        for vector in inputs:

            heads = []

            for head in range(
                self.number_of_heads
            ):

                start = (
                    head *
                    self.head_dimension
                )

                end = (
                    start +
                    self.head_dimension
                )

                heads.append(
                    vector[start:end]
                )

            split.append(heads)

        return split


    def _combine_heads(self, outputs):

        combined = []

        sequence_length = len(
            outputs[0]
        )


        for position in range(
            sequence_length
        ):

            vector = []

            for head in range(
                self.number_of_heads
            ):

                vector.extend(
                    outputs[head][position]
                )

            combined.append(vector)


        return combined


    def __call__(self, inputs):

        split_inputs = self._split_heads(
            inputs
        )


        head_outputs = []


        for head_index in range(
            self.number_of_heads
        ):

            head_input = [
                position[head_index]
                for position in split_inputs
            ]


            head_output = self.heads[
                head_index
            ](
                head_input
            )


            head_outputs.append(
                head_output
            )


        combined = self._combine_heads(
            head_outputs
        )


        return matrix_multiply(
            combined,
            self.output_projection
        )
