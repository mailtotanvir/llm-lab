"""
Attention demonstration.

Run:

python examples/05_attention.py
"""

from primitives.attention import attention


def main():

    Q = [
        [1,0],
        [0,1],
    ]

    K = [
        [1,0],
        [0,1],
    ]

    V = [
        [10,0],
        [0,20],
    ]


    print(
        attention(
            Q,
            K,
            V,
        )
    )


    print(
        "\nCausal attention"
    )


    print(
        attention(
            Q,
            K,
            V,
            mask=True,
        )
    )


if __name__ == "__main__":

    main()