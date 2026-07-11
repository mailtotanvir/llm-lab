"""
Integration tests.

These tests verify that primitives compose together.

The goal is not testing individual equations,
but checking the learning pipeline.
"""

import pytest

from primitives.attention import attention
from primitives.autodiff import Value
from primitives.embeddings import EmbeddingTable
from primitives.matrix import Matrix
from primitives.tensor import Tensor
from primitives.vector import Vector


def test_vector_to_matrix_pipeline():

    x = Vector([1,2])

    A = Matrix([
        [2,0],
        [0,3],
    ])

    result = A.matvec(x)

    assert result == Vector(
        [2,6]
    )


def test_tensor_pipeline():

    tensor = Tensor(
        [
            [1,2],
            [3,4],
        ]
    )

    assert tensor.reshape(
        (4,)
    ).shape == (
        4,
    )


def test_embedding_attention_pipeline():

    embeddings = EmbeddingTable(
        [
            [1,0],
            [0,1],
        ]
    )


    Q = [
        embeddings.lookup(0)
    ]

    K = [
        embeddings.lookup(0),
        embeddings.lookup(1),
    ]

    V = K


    result = attention(
        Q,
        K,
        V,
    )


    assert len(result)==1

    assert len(result[0])==2


def test_autodiff_training_step():

    weight = Value(
        2
    )

    prediction = weight * 3

    loss = prediction * prediction

    loss.backward()


    assert weight.grad != 0