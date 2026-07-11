"""
Embedding and positional encoding demo.

Run:

python examples/06_embeddings.py
"""

from primitives.embeddings import EmbeddingTable
from primitives.positional_encoding import (
    sinusoidal_encoding,
)


def main():

    table = EmbeddingTable(
        [
            [1,0,0],
            [0.9,0.1,0],
            [0,1,0],
        ]
    )


    print(
        "Embedding:"
    )

    print(
        table.lookup(0)
    )


    print(
        "\nNearest neighbors:"
    )

    print(
        table.nearest_neighbors(
            0
        )
    )


    print(
        "\nPosition encoding:"
    )

    print(
        sinusoidal_encoding(
            5,
            8,
        )
    )


if __name__=="__main__":

    main()