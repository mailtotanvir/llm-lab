"""
Computational Primitives
========================

A small educational library implementing the mathematical foundations of
modern machine learning and Large Language Models from first principles.

Design Goals
------------
- Pure Python implementations.
- Clear mathematics.
- Readability over cleverness.
- Minimal dependencies.
- Suitable for stepping through with a debugger.

The package is organized as a sequence of increasingly sophisticated
computational abstractions:

    Vector
        ↓
    Matrix
        ↓
    Tensor
        ↓
    Statistics
        ↓
    Probability
        ↓
    Automatic Differentiation
        ↓
    Attention
        ↓
    Embeddings
        ↓
    Transformers
"""

from .vector import Vector

__all__ = [
    "Vector",
]

__version__ = "0.1.0"