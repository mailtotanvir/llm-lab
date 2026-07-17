from .layer_norm import LayerNorm
from .multi_head_attention import MultiHeadAttention
from .feed_forward import FeedForwardNetwork
from .residual import ResidualConnection


class TransformerBlock:
    """
    Complete Transformer block.

    Architecture:

    x

    LayerNorm

    MultiHeadAttention

    Residual

    LayerNorm

    FeedForward

    Residual
    """

    def __init__(
        self,
        embedding_dimension,
        number_of_heads,
        hidden_dimension
    ):

        self.attention = MultiHeadAttention(
            embedding_dimension,
            number_of_heads
        )


        self.feed_forward = FeedForwardNetwork(
            embedding_dimension,
            hidden_dimension
        )


        self.attention_norm = LayerNorm()

        self.feed_forward_norm = LayerNorm()


        self.attention_residual = ResidualConnection(
            self.attention
        )


        self.feed_forward_residual = ResidualConnection(
            self.feed_forward
        )


    def __call__(self, inputs):

        normalized = self.attention_norm(
            inputs
        )


        attention_output = self.attention_residual(
            normalized
        )


        normalized = self.feed_forward_norm(
            attention_output
        )


        output = self.feed_forward_residual(
            normalized
        )


        return output
