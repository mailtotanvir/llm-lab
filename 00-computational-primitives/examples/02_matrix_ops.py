"""
Matrix primitive demonstration.

Run:

    python examples/02_matrix_ops.py
"""

from primitives.matrix import Matrix
from primitives.vector import Vector


def main():

    A = Matrix([
        [1, 2],
        [3, 4],
    ])

    B = Matrix([
        [5, 6],
        [7, 8],
    ])

    x = Vector([2, 3])

    print("Matrix A")
    print(A)

    print("\nMatrix B")
    print(B)

    print("\nTranspose(A)")
    print(A.T)

    print("\nA + B")
    print(A + B)

    print("\nA @ B")
    print(A @ B)

    print("\nA @ x")
    print(A.matvec(x))

    print("\nTrace(A)")
    print(A.trace())

    print("\nFrobenius Norm(A)")
    print(A.frobenius_norm())


if __name__ == "__main__":
    main()