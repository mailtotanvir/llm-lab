from transformer.positional_encoding import PositionalEncoding


def test_position_encoding_shape():

    encoding = PositionalEncoding(
        max_length=10,
        embedding_dimension=6
    )

    output = encoding(5)

    assert len(output) == 5

    assert len(output[0]) == 6



def test_positions_are_different():

    encoding = PositionalEncoding(
        max_length=10,
        embedding_dimension=6
    )

    output = encoding(3)

    assert output[0] != output[1]



def test_first_position():

    encoding = PositionalEncoding(
        max_length=10,
        embedding_dimension=4
    )

    output = encoding(1)

    assert output[0][0] == 0.0

    assert output[0][2] == 0.0
