import math

from transformer.layer_norm import LayerNorm



def test_layer_norm_shape():

    norm = LayerNorm()


    inputs = [
        [
            1.0,
            2.0,
            3.0,
            4.0,
        ]
    ]


    output = norm(inputs)


    assert len(output) == 1

    assert len(output[0]) == 4



def test_layer_norm_mean_is_zero():

    norm = LayerNorm()


    inputs = [
        [
            1.0,
            2.0,
            3.0,
            4.0,
        ]
    ]


    output = norm(inputs)


    mean = sum(output[0]) / len(output[0])


    assert math.isclose(
        mean,
        0.0,
        abs_tol=1e-6
    )
