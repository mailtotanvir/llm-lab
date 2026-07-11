import pytest

from primitives.attention import (
    attention,
    causal_mask,
)


def test_causal_mask():

    scores = [
        [1,2,3],
        [4,5,6],
        [7,8,9],
    ]

    result = causal_mask(scores)

    assert result[0][1] == float("-inf")

    assert result[1][2] == float("-inf")

    assert result[2][0] == 7


def test_attention_shape():

    Q = [
        [1,0],
        [0,1],
    ]

    K = [
        [1,0],
        [0,1],
    ]

    V = [
        [10,0],
        [0,20],
    ]


    output = attention(
        Q,
        K,
        V,
    )

    assert len(output) == 2

    assert len(output[0]) == 2


def test_attention_causal():

    Q = [
        [1],
        [1],
    ]

    K = [
        [1],
        [1],
    ]

    V = [
        [5],
        [10],
    ]


    output = attention(
        Q,
        K,
        V,
        mask=True,
    )


    assert output[0][0] == pytest.approx(5)

    assert output[1][0] > 5