"""
embeddings.py
=============

Word embeddings from first principles.

A language model does not understand words.

It understands vectors.

Embedding:

    token_id → vector

Implemented:

- one-hot encoding
- embedding table
- cosine similarity
- nearest neighbor search
"""

from __future__ import annotations

from math import sqrt


def one_hot(
    index: int,
    size: int,
) -> list[float]:
    """
    Convert category index into vector.

    Example:

    index=2,size=5

    [0,0,1,0,0]
    """

    if index < 0 or index >= size:
        raise ValueError(
            "Index outside vocabulary."
        )

    vector = [0.0] * size

    vector[index] = 1.0

    return vector


def cosine_similarity(
    a: list[float],
    b: list[float],
) -> float:

    numerator = sum(
        x*y
        for x,y in zip(a, b, strict=True)
    )

    norm_a = sqrt(
        sum(x*x for x in a)
    )

    norm_b = sqrt(
        sum(x*x for x in b)
    )

    if norm_a == 0 or norm_b == 0:
        raise ValueError(
            "Zero vector."
        )

    return numerator / (
        norm_a * norm_b
    )


class EmbeddingTable:
    """
    Simple embedding lookup table.

    Matrix:

        vocabulary_size × embedding_dimension
    """

    def __init__(
        self,
        embeddings: list[list[float]],
    ):

        self.embeddings = embeddings


    @property
    def vocabulary_size(self):

        return len(
            self.embeddings
        )


    @property
    def dimension(self):

        return len(
            self.embeddings[0]
        )


    def lookup(
        self,
        token_id:int,
    ) -> list[float]:

        return self.embeddings[token_id]


    def similarity(
        self,
        token_a:int,
        token_b:int,
    ) -> float:

        return cosine_similarity(
            self.lookup(token_a),
            self.lookup(token_b),
        )


    def nearest_neighbors(
        self,
        token_id:int,
        k:int=3,
    ):

        target = self.lookup(
            token_id
        )

        scores=[]

        for index,vector in enumerate(
            self.embeddings
        ):

            if index == token_id:
                continue

            scores.append(
                (
                    index,
                    cosine_similarity(
                        target,
                        vector,
                    )
                )
            )


        scores.sort(
            key=lambda x:x[1],
            reverse=True,
        )

        return scores[:k]