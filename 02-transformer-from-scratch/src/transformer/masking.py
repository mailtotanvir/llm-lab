def create_causal_mask(sequence_length):
    """
    Create lower triangular causal mask.

    1 = allowed attention
    0 = blocked attention

    Example length=3:

    [
        [1,0,0],
        [1,1,0],
        [1,1,1]
    ]
    """

    mask = []

    for row in range(sequence_length):

        mask_row = []

        for column in range(sequence_length):

            if column <= row:
                mask_row.append(1)

            else:
                mask_row.append(0)

        mask.append(mask_row)

    return mask



def apply_causal_mask(scores, mask):
    """
    Replace blocked positions with
    a very negative number.

    Softmax will make these positions
    effectively zero probability.
    """

    masked_scores = []

    for score_row, mask_row in zip(scores, mask):

        new_row = []

        for score, allowed in zip(score_row, mask_row):

            if allowed:
                new_row.append(score)

            else:
                new_row.append(float("-inf"))

        masked_scores.append(new_row)

    return masked_scores
