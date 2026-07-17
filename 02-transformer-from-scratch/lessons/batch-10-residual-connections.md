# Batch 10 - Residual Connections

## The Deep Network Problem

As networks become deeper:

layer 1

|

layer 2

|

layer 3

|

...

|

layer N


training becomes harder.

Gradients can become weaker.

---

## Residual Idea

Instead of learning:

output = F(x)


learn:

output = x + F(x)


The original input gets a direct path.

---

## Why It Helps

The network can choose:

1. Keep the original information

2. Add a learned modification


If a layer is not useful, the residual path preserves the signal.

---

## Transformer Usage

A Transformer block contains residual paths:

Input

|

Attention

|

+

(original input)


then:

Feed Forward

|

+

(original input)


---

## Current Transformer Components

Implemented:

✓ Embeddings

✓ Positional Encoding

✓ Attention

✓ Multi-head Attention

✓ Feed Forward

✓ Residual Connections


---

## Next Batch

Batch-11:

Layer Normalization.

This stabilizes activations and allows very deep Transformer networks.
