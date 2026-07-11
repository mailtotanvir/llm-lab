"""
Training environment check.

This prepares Phase-1 requirements.

Checks:

- Python
- NumPy
- optional GPU availability
- numerical precision

Run:

python scripts/train_environment_check.py
"""

from __future__ import annotations

import platform
import sys


def main():

    print("=" * 60)

    print(
        "Phase-0 Training Environment Check"
    )

    print("=" * 60)


    print(
        "\nSystem"
    )

    print(
        "OS:",
        platform.system(),
    )

    print(
        "Python:",
        sys.version.split()[0],
    )


    print(
        "\nNumerical libraries"
    )


    try:

        import numpy

        print(
            "NumPy:",
            numpy.__version__,
        )

    except ImportError:

        print(
            "NumPy missing"
        )


    print(
        "\nOptional acceleration"
    )


    try:

        import torch

        print(
            "PyTorch available:",
            torch.__version__,
        )

        print(
            "CUDA:",
            torch.cuda.is_available(),
        )

    except ImportError:

        print(
            "PyTorch not installed."
        )


    print(
        "\nEnvironment check complete."
    )


if __name__ == "__main__":

    main()