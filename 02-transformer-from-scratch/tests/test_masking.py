from transformer.masking import (
    create_causal_mask,
    apply_causal_mask,
)


def test_causal_mask_shape():

    mask = create_causal_mask(4)

    assert len(mask) == 4

    assert len(mask[0]) == 4



def test_future_tokens_blocked():

    mask = create_causal_mask(3)

    assert mask == [
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
    ]



def test_mask_removes_future_attention():

    scores = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ]


    mask = create_causal_mask(3)


    masked = apply_causal_mask(
        scores,
        mask
    )


    assert masked[0][1] == float("-inf")

    assert masked[0][2] == float("-inf")

    assert masked[2][1] == 8.0
