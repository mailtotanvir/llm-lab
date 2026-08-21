"""
Cached Attention
================

Single-token attention using the KV cache, and its full-sequence
counterpart used to prove they are equivalent.

Mathematics
-----------
Full causal attention for one head:

    scores = (Q K^T) / sqrt(d_k)
    A = softmax(scores)   masked to the first t+1 positions
    output = A V

During generation, the new token at position t is the only query.
The keys and values for positions 0..t-1 come from the cache, so
there is no causal mask to apply: every cached position is in the
past by construction. This removes the entire masked-score matrix
from the hot loop.
"""

from __future__ import annotations

import numpy as np

from inference.kv_cache import KVCache


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def full_causal_attention(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """
    Standard causal multi-head self-attention over a full sequence.

    Parameters
    ----------
    queries, keys, values : (seq_len, num_heads, head_dim)

    Returns
    -------
    (seq_len, num_heads, head_dim)
    """
    seq_len, num_heads, head_dim = queries.shape

    # (num_heads, seq_len, head_dim)
    q = np.transpose(queries, (1, 0, 2))
    k = np.transpose(keys, (1, 0, 2))
    v = np.transpose(values, (1, 0, 2))

    scores = q @ np.transpose(k, (0, 2, 1)) / np.sqrt(head_dim)

    # Causal mask: position i may only attend to positions <= i
    mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
    scores = np.where(mask, -np.inf, scores)

    attention = softmax(scores)

    # (num_heads, seq_len, head_dim) -> (seq_len, num_heads, head_dim)
    return np.transpose(attention @ v, (1, 0, 2))


def cached_attention_step(
    query: np.ndarray,
    cache: KVCache,
) -> np.ndarray:
    """
    Attention output for a single new-token query against the cache.

    The caller has already appended this token's key/value to the
    cache, so the cache contains exactly the visible history
    (positions 0..t). No mask is needed.

    Parameters
    ----------
    query : (num_heads, head_dim)
        Query vector(s) of the newest token.
    cache : KVCache
        Cache holding keys/values for positions 0..t (inclusive).

    Returns
    -------
    (num_heads, head_dim)
    """
    keys, values = cache.get()  # (t+1, num_heads, head_dim) each

    # (num_heads, t+1) scores: one row of the full score matrix
    scores = np.einsum("hd,thd->ht", query, keys) / np.sqrt(cache.head_dim)

    attention = softmax(scores)  # (num_heads, t+1)

    # (num_heads, head_dim)
    return np.einsum("ht,thd->hd", attention, values)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    seq_len, num_heads, head_dim = 5, 2, 8

    q = rng.standard_normal((seq_len, num_heads, head_dim))
    k = rng.standard_normal((seq_len, num_heads, head_dim))
    v = rng.standard_normal((seq_len, num_heads, head_dim))

    full = full_causal_attention(q, k, v)

    cache = KVCache(seq_len, num_heads, head_dim)
    cached = np.zeros_like(full)
    for t in range(seq_len):
        cache.append(k[t : t + 1], v[t : t + 1])
        cached[t] = cached_attention_step(q[t], cache)

    print("max |full - cached| =", np.max(np.abs(full - cached)))
