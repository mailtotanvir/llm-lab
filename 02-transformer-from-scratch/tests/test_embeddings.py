from transformer.embeddings import Embedding


def test_embedding_shape():

    embedding = Embedding(
        vocabulary_size=10,
        embedding_dimension=4
    )

    output = embedding(
        [1, 3, 5]
    )

    assert len(output) == 3

    assert len(output[0]) == 4



def test_embedding_lookup():

    embedding = Embedding(
        vocabulary_size=5,
        embedding_dimension=3
    )

    output = embedding(
        [2]
    )

    assert output[0] == embedding.weights[2]
