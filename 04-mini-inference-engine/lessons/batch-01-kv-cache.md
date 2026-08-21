# Batch 01 — The KV Cache

## Learning Objective

Understand the single most important optimization in LLM inference:
why generation does not need to recompute attention over the entire
history for every new token.

---

# The Problem

Autoregressive generation produces one token at a time:

```
prompt:      [t1, t2, t3]
step 1:      [t1, t2, t3, t4]
step 2:      [t1, t2, t3, t4, t5]
...
```

At every step, the new token attends to all previous tokens. A naive
implementation reruns the full transformer over the whole sequence
each time:

```
step t:  compute keys/values for ALL t tokens, then attend
```

The keys and values of past tokens never change. The attention
output for token t only depends on:

* its own query (new)
* all previous keys and values (unchanged)

Recomputing them is pure waste.

---

# The Solution

Store the keys and values as they are produced:

```
step 1:  K = [k1]                V = [v1]
step 2:  K = [k1, k2]            V = [v1, v2]
step 3:  K = [k1, k2, k3]        V = [v1, v2, v3]
```

Each step computes only the new token's q, k, v — constant work per
step — and appends k, v to the cache.

Complexity for generating n tokens after a prompt of length p:

```
no cache:  O((p + n)^2)  attention work
cached:    O(p^2 + n)    attention work  (prefill + decode)
```

---

# The Cost: Memory

The cache is not free. For every layer:

```
cache size = 2 * seq_len * num_heads * head_dim floats
```

Multiplied by the number of layers. A 70B-class model serving a
long context can spend more memory on KV caches than on weights.
This is the motivation for techniques like GQA, MQA, sliding-window
attention, and KV cache quantization.

---

# Implementation

`src/inference/kv_cache.py` implements an append-only, pre-allocated
cache per attention layer:

* `append(keys, values)` — add new tokens, raise on overflow
* `get()` — return valid slices of the storage
* `reset()` — clear for a new request
* `is_full` — respects a maximum context length

Pre-allocating one `(max_length, num_heads, head_dim)` block avoids
repeated array concatenation, mirroring how production engines
allocate paged KV buffers up front.

Run the demo:

```
PYTHONPATH=src python -m inference.kv_cache
```
