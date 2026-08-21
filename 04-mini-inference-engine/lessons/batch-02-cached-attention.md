# Batch 02 — Cached Attention

## Learning Objective

Implement single-token attention against the KV cache and prove it
is mathematically identical to full causal attention.

---

# Full Causal Attention (Recap)

For one head over a sequence of length t:

```
scores = Q K^T / sqrt(d_k)          (t x t)
A      = softmax(scores, mask)      masked to lower triangle
output = A V
```

The causal mask sets every "future" score to -inf so token i can
only attend to positions <= i.

---

# The Cached Step

During decoding there is exactly ONE query: the newest token, at
position t. Its visible history is positions 0..t, all of which
are already in the cache.

```
scores = q_new · K_cache / sqrt(d_k)     (1 x t+1)
A      = softmax(scores)                 no mask needed!
output = A V_cache
```

Two things disappeared from the hot loop:

1. The (t x t) score matrix — now a single row.
2. The causal mask — every cached position is in the past by
   construction.

This is why decoding is memory-bandwidth bound, not compute bound:
each step streams the cache once and does almost no arithmetic
relative to the data moved.

---

# Equivalence

Full attention at position t computes:

```
softmax([q·k_0, ..., q·k_t]) @ [v_0; ...; v_t]
```

The cached step computes exactly the same expression, just for one
row at a time. The test suite verifies:

```
cached_step(q_t) == full_causal_attention(Q, K, V)[t]
```

for random inputs across several shapes, to a tolerance of 1e-12.
The demo prints the maximum deviation:

```
PYTHONPATH=src python -m inference.cached_attention
# max |full - cached| = 2.2e-16   (float rounding only)
```

---

# Implementation Notes

* Multi-head support: scores for all heads computed in one
  `einsum("hd,thd->ht", ...)`.
* Numerically stable softmax (subtract the max before `exp`).
* Scale by `1/sqrt(head_dim)` exactly as in training, so cached
  and training-time attention agree bit-for-bit up to rounding.
