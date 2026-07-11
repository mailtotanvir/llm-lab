"""
Matrix multiplication benchmark.

Compare:

- educational Matrix implementation
- NumPy matrix multiplication
"""

import time

import numpy as np

from primitives.matrix import Matrix


def benchmark_python():

    size = 50

    a = Matrix(
        [
            [
                float(i+j)
                for j in range(size)
            ]
            for i in range(size)
        ]
    )

    b = a.copy()

    start = time.perf_counter()

    for _ in range(10):

        a @ b

    end = time.perf_counter()

    return end-start



def benchmark_numpy():

    size = 50

    a = np.random.rand(
        size,
        size,
    )

    b = np.random.rand(
        size,
        size,
    )

    start=time.perf_counter()

    for _ in range(10):

        a @ b

    end=time.perf_counter()

    return end-start



def main():

    print(
        "Matrix benchmark"
    )

    print(
        "Python:",
        benchmark_python(),
    )

    print(
        "NumPy:",
        benchmark_numpy(),
    )


if __name__=="__main__":

    main()