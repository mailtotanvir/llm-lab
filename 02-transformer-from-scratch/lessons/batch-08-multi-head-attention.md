# Batch 08 - Multi Head Attention

## Why Multiple Heads?

A single attention mechanism learns one pattern of relationships.

Language contains many relationships:

- syntax
- meaning
- position
- long distance dependencies


Multiple heads allow the model to learn different patterns.


---

## Architecture

Input:

token vectors


|

Split into multiple heads


|

Head 1

Head 2

Head 3

...


|

Concatenate outputs


|

Projection layer


|

Final representation


---

## Mathematics

Each head computes:

Attention(Q,K,V)


where each head has different learned projections:

QWq

KWk

VWv


---

## GPT Architecture

Every Transformer block contains:

Multi-head attention

+

Feed Forward Network


These blocks are stacked many times.


---

## Current Pipeline

text

|

tokenizer

|

embeddings

|

positional encoding

|

multi-head attention


---

## Next Batch

Batch-9:

Feed Forward Network.

The second major component of every Transformer block.
