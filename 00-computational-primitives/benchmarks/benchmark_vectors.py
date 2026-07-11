"""
Vector benchmark.

Compare:

- pure Python Vector implementation
- NumPy implementation

The purpose is not speed.
The purpose is understanding the tradeoff between
clarity and optimized numerical libraries.
"""

import time

import numpy as np

from primitives.vector import Vector


def benchmark_python():

    a = Vector(range(10000))
    b = Vector(range(10000))

    start = time.perf_counter()

    for _ in range(1000):
        a.dot(b)

    end = time.perf_counter()

    return end - start


def benchmark_numpy():

    a = np.arange(10000)
    b = np.arange(10000)

    start = time.perf_counter()

    for _ in range(1000):
        np.dot(a, b)

    end = time.perf_counter()

    return end - start


def main():

    python_time = benchmark_python()

    numpy_time = benchmark_numpy()

    print(
        "Pure Python:",
        python_time,
        "seconds",
    )

    print(
        "NumPy:",
        numpy_time,
        "seconds",
    )


if __name__ == "__main__":

    main()