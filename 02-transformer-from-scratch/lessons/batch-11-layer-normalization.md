# Batch 11 - Layer Normalization

## Problem

Deep Transformer networks repeatedly modify token representations.

Without normalization:

values can become unstable.


---

## Layer Normalization

For each token vector:

1. Calculate mean

2. Calculate variance

3. Normalize values


Formula:

(x - mean) / sqrt(variance + epsilon)


---

## Why LayerNorm?

It provides:

- stable activations
- smoother optimization
- better gradient flow


---

## Transformer Block Pattern

A modern Transformer uses:

Input

|

LayerNorm

|

Attention

|

Residual Addition


then:

LayerNorm

|

Feed Forward

|

Residual Addition


---

## Transformer Components Complete

Implemented:

✓ Embeddings

✓ Positional Encoding

✓ Attention

✓ Multi Head Attention

✓ Feed Forward

✓ Residual Connections

✓ Layer Normalization


---

## Next Batch

Batch-12:

Assemble the first complete Transformer Block.
