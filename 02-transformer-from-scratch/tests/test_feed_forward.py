from transformer.feed_forward import (
    FeedForwardNetwork
)


def test_feed_forward_output_shape():

    network = FeedForwardNetwork(
        embedding_dimension=4,
        hidden_dimension=8
    )


    inputs = [
        [
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            0.0,
            1.0,
            0.0,
            0.0,
        ],
    ]


    output = network(inputs)


    assert len(output) == 2

    assert len(output[0]) == 4



def test_relu_behavior():

    network = FeedForwardNetwork(
        embedding_dimension=2,
        hidden_dimension=4
    )


    assert network._relu(-5) == 0

    assert network._relu(5) == 5
