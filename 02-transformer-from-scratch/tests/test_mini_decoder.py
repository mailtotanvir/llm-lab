from transformer.mini_decoder import MiniDecoder



def test_mini_decoder_output_shape():

    model = MiniDecoder(
        vocabulary_size=20,
        embedding_dimension=8,
        number_of_heads=2,
        hidden_dimension=16,
        number_of_layers=2,
        maximum_sequence_length=10,
    )


    token_ids = [
        1,
        5,
        7,
    ]


    output = model(
        token_ids
    )


    assert len(output) == 3

    assert len(output[0]) == 20



def test_decoder_handles_single_token():

    model = MiniDecoder(
        vocabulary_size=10,
        embedding_dimension=4,
        number_of_heads=2,
        hidden_dimension=8,
        number_of_layers=1,
        maximum_sequence_length=5,
    )


    output = model(
        [3]
    )


    assert len(output) == 1

    assert len(output[0]) == 10
