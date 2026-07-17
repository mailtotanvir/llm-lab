import math

from .softmax import softmax


def dot_product(vector_a, vector_b):
    """
    Compute dot product between two vectors.
    """

    return sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )


def transpose(matrix):
    """
    Transpose a matrix.
    """

    return [
        list(row)
        for row in zip(*matrix)
    ]


def matrix_multiply(matrix_a, matrix_b):
    """
    Matrix multiplication.

    matrix_a:
    rows x columns

    matrix_b:
    columns x output
    """

    result = []

    for row in matrix_a:

        output_row = []

        for column in transpose(matrix_b):

            output_row.append(
                sum(
                    a * b
                    for a, b in zip(row, column)
                )
            )

        result.append(output_row)

    return result



def scaled_dot_product_attention(
    queries,
    keys,
    values
):
    """
    Scaled Dot Product Attention.

    Attention(Q,K,V)

    =
    
    softmax(QK^T / sqrt(dk))V
    """

    key_dimension = len(keys[0])


    key_transpose = transpose(keys)


    scores = matrix_multiply(
        queries,
        key_transpose
    )


    scaled_scores = [
        [
            value / math.sqrt(key_dimension)
            for value in row
        ]
        for row in scores
    ]


    attention_weights = [
        softmax(row)
        for row in scaled_scores
    ]


    output = matrix_multiply(
        attention_weights,
        values
    )


    return output
