import pytest

from transformer.multi_head_attention import (
    MultiHeadAttention
)


def test_multi_head_output_shape():

    attention = MultiHeadAttention(
        embedding_dimension=8,
        number_of_heads=2
    )


    inputs = [
        [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    ]


    output = attention(inputs)


    assert len(output) == 2

    assert len(output[0]) == 8



def test_invalid_head_dimension():

    with pytest.raises(ValueError):

        MultiHeadAttention(
            embedding_dimension=7,
            number_of_heads=2
        )
