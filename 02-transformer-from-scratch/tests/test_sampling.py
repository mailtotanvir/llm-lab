from transformer.sampling import (
    argmax,
    sample_token,
)



def test_argmax():

    values = [
        0.1,
        0.8,
        0.2,
    ]


    assert argmax(values) == 1



def test_sample_token():

    probabilities = [
        0.0,
        1.0,
        0.0,
    ]


    token = sample_token(
        probabilities
    )


    assert token == 1
