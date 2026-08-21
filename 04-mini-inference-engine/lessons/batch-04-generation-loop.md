# Batch 04 — The Generation Loop

## Learning Objective

Assemble the KV cache (batch 01), cached attention (batch 02), and
sampling decoders (batch 03) into a complete autoregressive
generation loop, and verify the cached path is exact.

---

# Anatomy of a Generation Loop

```
        prompt tokens
              |
              v
    +------------------+       +------------------+
    |     PREFILL      |       |      DECODE      |
    | process whole    | ----> | one token at a   |
    | prompt, fill KV  |  logits| time: q + cache  |
    | cache once       |       | -> logits -> sample
    +------------------+       +------------------+
                                        |
                                 next token, append
                                 k/v to cache, repeat
```

## Prefill

The prompt is processed in one parallel pass. This is the
compute-heavy part (all the prompt's tokens attend to each other)
and the part GPUs are good at.

## Decode

Each step:

1. Embed the last generated token.
2. Compute its q, k, v (constant work).
3. Append k, v to the cache.
4. Attend: one query against the whole cache.
5. Project to logits, sample a token.
6. Repeat until EOS or max length.

Decoding is sequential — one token at a time, each depending on
the previous — which is why inference throughput is dominated by
memory bandwidth and batching efficiency.

---

# Verification: Cached == Full

`Generator.generate` uses the cache; `Generator.generate_uncached`
recomputes full attention at every step. With identical seeds and
identical sampling, the two must produce identical sequences:

```
PYTHONPATH=src python -m inference.generation
# cached   : [23, 22, 18, 6, 1, 22, 0, 23, 22, 6]
# uncached : [23, 22, 18, 6, 1, 22, 0, 23, 22, 6]
# identical: True
```

Any divergence would mean the cache corrupts the history — the
single most common class of inference-engine bugs (off-by-one
positions, stale masks, wrong cache slot).

---

# A Tiny Self-Contained Model

`TinyAttentionLM` is a one-head causal attention LM:

```
token embedding -> Q/K/V projection -> causal attention -> linear head
```

Random weights, no training. The model exists to exercise the
loop; what matters is that the engine machinery is exact.

---

# Where to Go Next

Production engines extend this loop with:

* batching: many requests sharing the decode step (continuous
  batching, paged KV caches like vLLM)
* quantization: int8/fp8 weights and caches
* speculative decoding: a draft model proposes, the main model
  verifies
* structured output: masking logits to force valid grammars
