"""
attention.py
============

Self-attention implemented from first principles.

The central computation behind Transformers.

Given:

    Query matrix Q
    Key matrix K
    Value matrix V


Attention:

    Attention(Q,K,V)
        =
    softmax(QKᵀ / sqrt(dk))V


Implemented:

- dot product attention
- causal masking
- scaled attention

No deep learning framework.
"""

from __future__ import annotations

from math import sqrt

from .matrix import Matrix
from .probability import softmax


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    """
    Transpose a 2D list.
    """

    return [
        [
            row[i]
            for row in matrix
        ]
        for i in range(len(matrix[0]))
    ]


def dot(
    a: list[float],
    b: list[float],
) -> float:

    return sum(
        x*y
        for x,y in zip(a,b)
    )


def matrix_multiply(
    a: list[list[float]],
    b: list[list[float]],
) -> list[list[float]]:

    bt = transpose(b)

    return [
        [
            dot(row,col)
            for col in bt
        ]
        for row in a
    ]


def scale(
    matrix: list[list[float]],
    factor: float,
):

    return [
        [
            value * factor
            for value in row
        ]
        for row in matrix
    ]


def causal_mask(
    scores: list[list[float]],
):

    masked = []

    for i,row in enumerate(scores):

        new_row=[]

        for j,value in enumerate(row):

            if j > i:

                new_row.append(
                    float("-inf")
                )

            else:

                new_row.append(value)

        masked.append(new_row)

    return masked


def row_softmax(
    matrix: list[list[float]],
):

    return [
        softmax(row)
        for row in matrix
    ]


def attention(
    Q: list[list[float]],
    K: list[list[float]],
    V: list[list[float]],
    mask: bool = False,
):

    dk = len(K[0])

    scores = matrix_multiply(
        Q,
        transpose(K),
    )

    scores = scale(
        scores,
        1 / sqrt(dk),
    )

    if mask:

        scores = causal_mask(
            scores
        )

    weights = row_softmax(
        scores
    )

    output = matrix_multiply(
        weights,
        V,
    )

    return output