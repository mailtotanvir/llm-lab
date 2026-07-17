# Batch 12 - Transformer Block

## The Fundamental GPT Unit

A Transformer model is built by stacking Transformer Blocks.

One block contains:

1. Layer Normalization

2. Multi Head Attention

3. Residual Connection

4. Layer Normalization

5. Feed Forward Network

6. Residual Connection


---

## Architecture


Input

|

LayerNorm

|

Multi Head Attention

|

Add residual

|

LayerNorm

|

Feed Forward

|

Add residual

|

Output


---

## Why This Design?

Attention allows tokens to exchange information.

Feed Forward transforms each token representation.

Residual connections preserve information.

LayerNorm keeps computation stable.


Together they create a powerful repeated computation unit.


---

## Current Progress

We have now implemented:

✓ Tokenization

✓ Embeddings

✓ Positional Encoding

✓ Attention

✓ Multi Head Attention

✓ Feed Forward

✓ Residual Connections

✓ Layer Normalization

✓ Transformer Block


---

## Next Batch

Batch-13:

Mini Decoder.

We will stack Transformer Blocks and add the language-model prediction head.
