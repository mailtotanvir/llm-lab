# Batch 04 - Softmax

## Why Softmax?

Neural networks often produce arbitrary scores.

Example:

[2.5, 1.2, -0.4]

These values do not represent probabilities.

Softmax transforms them into:

[0.68, 0.18, 0.14]


---

## Mathematical Definition

For each value:

softmax(x)

=

exp(x)

divided by

sum of all exp(values)


---

## Properties

Softmax output:

- every value is positive
- values sum to 1
- larger inputs receive larger probabilities


---

## Role in Transformers

Attention works by:

1. Compare tokens

2. Produce similarity scores

3. Apply softmax

4. Use probabilities to combine information


The core attention pipeline:

Query

+

Key

|

dot product

|

scores

|

softmax

|

attention weights

|

weighted Value


---

## Current Pipeline

text

|

tokenizer

|

token ids

|

embedding

|

positional encoding

|

transformer input


---

## Next Batch

Batch-5:

Scaled Dot Product Attention.

We implement the central equation from:

"Attention Is All You Need"


Attention(Q,K,V)

=

softmax(QKᵀ / sqrt(dk))V
