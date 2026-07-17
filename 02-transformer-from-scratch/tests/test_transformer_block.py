from transformer.transformer_block import TransformerBlock



def test_transformer_block_output_shape():

    block = TransformerBlock(
        embedding_dimension=8,
        number_of_heads=2,
        hidden_dimension=16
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


    output = block(inputs)


    assert len(output) == 2

    assert len(output[0]) == 8



def test_transformer_block_changes_representation():

    block = TransformerBlock(
        embedding_dimension=4,
        number_of_heads=2,
        hidden_dimension=8
    )


    inputs = [
        [
            1.0,
            2.0,
            3.0,
            4.0,
        ]
    ]


    output = block(inputs)


    assert output != inputs
