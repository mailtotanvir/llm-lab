from transformer.self_attention import SelfAttention


def test_self_attention_output_shape():

    attention = SelfAttention(
        embedding_dimension=4
    )


    inputs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]


    output = attention(inputs)


    assert len(output) == 3

    assert len(output[0]) == 4



def test_self_attention_returns_vectors():

    attention = SelfAttention(
        embedding_dimension=3
    )


    inputs = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ]


    output = attention(inputs)


    assert isinstance(
        output[0],
        list
    )

    assert len(output[0]) == 3
