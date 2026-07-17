# Batch 09 - Feed Forward Network

## Two Jobs Inside a Transformer

A Transformer block has two major operations:

1. Attention

2. Feed Forward Network


Attention:

"Which other tokens should I look at?"


Feed Forward:

"What should I compute with this information?"


---

## Architecture

The FFN contains two linear layers:

Input

|

Linear

|

Activation Function

|

Linear

|

Output


---

## Mathematics

The original Transformer uses:

FFN(x)

=

max(0, xW1+b1)W2+b2


The first layer expands the representation.

Example:

embedding dimension:

512


hidden dimension:

2048


Then the second layer projects back.


---

## Why Expand?

The larger hidden layer gives the network more capacity.

The model can learn complex transformations of token representations.


---

## Transformer Pipeline

Current progress:

text

|

tokenizer

|

embedding

|

positional encoding

|

multi-head attention

|

feed forward network


---

## Next Batch

Batch-10:

Residual Connections.

We add skip connections:

x + layer(x)

which make deep Transformers trainable.
