"""
KV Cache
========

The key optimization that makes autoregressive generation fast.

Mathematics
-----------
A transformer layer computes attention over the key/value vectors
of every previous token. During generation, token t+1 attends to
tokens 1..t. Those keys and values do not change, so recomputing
them for every new token is wasted work.

    step 1: K = [k1],              V = [v1]
    step 2: K = [k1, k2],          V = [v1, v2]
    step 3: K = [k1, k2, k3],      V = [v1, v2, v3]

The KV cache stores the history so each new token only computes
its own key and value (O(1) work per step instead of O(t)).

Memory
------
The cache costs:

    2 * num_layers * sequence_length * model_dim floats

This is why long contexts are memory expensive at inference time.
"""

from __future__ import annotations

import numpy as np


class KVCache:
    """
    Append-only cache of key and value vectors for one attention layer.

    Parameters
    ----------
    max_length : int
        Maximum number of tokens the cache can hold.
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension of each head.
    """

    def __init__(self, max_length: int, num_heads: int, head_dim: int):
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if head_dim <= 0:
            raise ValueError("head_dim must be positive")

        self.max_length = max_length
        self.num_heads = num_heads
        self.head_dim = head_dim

        # Pre-allocated storage: (max_length, num_heads, head_dim)
        self.keys = np.zeros((max_length, num_heads, head_dim), dtype=np.float64)
        self.values = np.zeros((max_length, num_heads, head_dim), dtype=np.float64)

        self.length = 0

    def append(self, keys: np.ndarray, values: np.ndarray) -> None:
        """
        Append key/value vectors for one or more new tokens.

        Parameters
        ----------
        keys, values : (new_tokens, num_heads, head_dim)
        """
        if keys.shape != values.shape:
            raise ValueError("keys and values must have identical shapes")
        if keys.ndim != 3 or keys.shape[1:] != (self.num_heads, self.head_dim):
            raise ValueError(
                "expected shape (new_tokens, num_heads, head_dim) = "
                f"(t, {self.num_heads}, {self.head_dim}), got {keys.shape}"
            )

        new_tokens = keys.shape[0]
        if self.length + new_tokens > self.max_length:
            raise ValueError(
                f"cache overflow: {self.length} + {new_tokens} > {self.max_length}"
            )

        self.keys[self.length : self.length + new_tokens] = keys
        self.values[self.length : self.length + new_tokens] = values
        self.length += new_tokens

    def get(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the cached keys and values.

        Returns
        -------
        tuple of (length, num_heads, head_dim) arrays.
        """
        return (
            self.keys[: self.length],
            self.values[: self.length],
        )

    @property
    def is_full(self) -> bool:
        return self.length >= self.max_length

    def reset(self) -> None:
        """Empty the cache for a new sequence."""
        self.length = 0


if __name__ == "__main__":
    cache = KVCache(max_length=8, num_heads=2, head_dim=4)

    rng = np.random.default_rng(0)

    for step in range(3):
        k = rng.standard_normal((1, 2, 4))
        v = rng.standard_normal((1, 2, 4))
        cache.append(k, v)

        keys, values = cache.get()
        print(f"step {step + 1}: cache holds {keys.shape[0]} token(s)")
