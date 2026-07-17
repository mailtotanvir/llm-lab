from .embeddings import Embedding
from .positional_encoding import PositionalEncoding
from .transformer_block import TransformerBlock
from .output_head import OutputHead


class MiniDecoder:
    """
    Small GPT-style decoder.

    Pipeline:

    token ids

    |

    embeddings

    +

    positional encoding

    |

    transformer blocks

    |

    vocabulary logits
    """

    def __init__(
        self,
        vocabulary_size,
        embedding_dimension,
        number_of_heads,
        hidden_dimension,
        number_of_layers,
        maximum_sequence_length
    ):

        self.embedding = Embedding(
            vocabulary_size,
            embedding_dimension
        )


        self.position = PositionalEncoding(
            maximum_sequence_length,
            embedding_dimension
        )


        self.blocks = [
            TransformerBlock(
                embedding_dimension,
                number_of_heads,
                hidden_dimension
            )
            for _ in range(number_of_layers)
        ]


        self.output_head = OutputHead(
            embedding_dimension,
            vocabulary_size
        )


    def __call__(self, token_ids):

        embeddings = self.embedding(
            token_ids
        )


        positions = self.position(
            len(token_ids)
        )


        x = [
            [
                value + position_value
                for value, position_value
                in zip(
                    token,
                    position
                )
            ]
            for token, position
            in zip(
                embeddings,
                positions
            )
        ]


        for block in self.blocks:

            x = block(x)


        logits = self.output_head(x)


        return logits
