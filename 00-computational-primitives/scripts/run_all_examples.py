"""
Run every Phase-0 example.

Usage:

    python scripts/run_all_examples.py

Purpose:

Run every example program to verify that the repository
is working correctly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


EXAMPLES = [
    "01_vectors.py",
    "02_matrix_ops.py",
    "03_probability.py",
    "04_autodiff.py",
    "05_attention.py",
    "06_embeddings.py",
]


def main():

    project_root = Path(__file__).resolve().parent.parent
    examples_dir = project_root / "examples"

    print("=" * 70)
    print("Running all Phase-0 examples")
    print("=" * 70)

    for example in EXAMPLES:

        path = examples_dir / example

        print(f"\n>>> {example}")

        subprocess.run(
            [sys.executable, str(path)],
            cwd=project_root,
            check=True,
        )

    print("\n" + "=" * 70)
    print("All examples completed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()