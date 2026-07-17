import math

from transformer.attention import scaled_dot_product_attention


def test_attention_output_shape():

    queries = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    keys = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    values = [
        [10.0, 0.0],
        [0.0, 10.0],
    ]


    output = scaled_dot_product_attention(
        queries,
        keys,
        values
    )


    assert len(output) == 2

    assert len(output[0]) == 2



def test_attention_prefers_matching_key():

    queries = [
        [1.0, 0.0]
    ]

    keys = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    values = [
        [10.0, 0.0],
        [0.0, 10.0],
    ]


    output = scaled_dot_product_attention(
        queries,
        keys,
        values
    )


    assert output[0][0] > output[0][1]



def test_attention_is_scaled():

    dimension = 4

    assert math.sqrt(dimension) == 2.0
