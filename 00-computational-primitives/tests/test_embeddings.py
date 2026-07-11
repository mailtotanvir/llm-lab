import pytest

from primitives.embeddings import (
    EmbeddingTable,
    cosine_similarity,
    one_hot,
)


def test_one_hot():

    assert one_hot(
        2,
        5,
    ) == [
        0,
        0,
        1,
        0,
        0,
    ]


def test_invalid_one_hot():

    with pytest.raises(ValueError):

        one_hot(
            5,
            5,
        )


def test_cosine_similarity():

    assert cosine_similarity(
        [1,0],
        [1,0],
    ) == pytest.approx(1.0)


def test_embedding_lookup():

    table = EmbeddingTable(
        [
            [1,0],
            [0,1],
        ]
    )


    assert table.lookup(0)==[
        1,
        0,
    ]


def test_embedding_similarity():

    table = EmbeddingTable(
        [
            [1,0],
            [0,1],
        ]
    )


    assert table.similarity(
        0,
        1,
    ) == pytest.approx(0.0)


def test_nearest_neighbor():

    table = EmbeddingTable(
        [
            [1,0],
            [0.9,0.1],
            [0,1],
        ]
    )


    result = table.nearest_neighbors(
        0,
        1,
    )


    assert result[0][0]==1