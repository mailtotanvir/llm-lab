"""
Vector primitive demonstration.

Run:

python examples/01_vectors.py
"""

from primitives.vector import Vector


def main():

    a = Vector([3, 4])
    b = Vector([1, 2])

    print("a =", a)
    print("b =", b)

    print("\nAddition")
    print(a + b)

    print("\nDot product")
    print(a.dot(b))

    print("\nNorm")
    print(a.norm())

    print("\nNormalized")
    print(a.normalize())

    print("\nCosine similarity")
    print(a.cosine_similarity(b))

    print("\nProjection")
    print(a.projection(b))


if __name__ == "__main__":
    main()