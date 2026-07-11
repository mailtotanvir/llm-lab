"""
Verify public package interface.

This prevents accidental breaking changes.
"""

from primitives.attention import attention
from primitives.autodiff import Value
from primitives.embeddings import EmbeddingTable
from primitives.matrix import Matrix
from primitives.probability import softmax
from primitives.tensor import Tensor
from primitives.tokenizer import WhitespaceTokenizer
from primitives.vector import Vector


def test_public_imports():

    assert Vector is not None

    assert Matrix is not None

    assert Tensor is not None

    assert Value is not None

    assert attention is not None

    assert softmax is not None

    assert EmbeddingTable is not None

    assert WhitespaceTokenizer is not None


def test_basic_end_to_end():

    tokenizer = WhitespaceTokenizer()

    tokenizer.fit(
        "hello world"
    )

    tokens = tokenizer.encode(
        "hello world"
    )


    assert len(tokens)==2


    embedding = EmbeddingTable(
        [
            [1,0],
            [0,1],
        ]
    )


    vectors = [
        embedding.lookup(token)
        for token in tokens
    ]


    assert len(vectors)==2