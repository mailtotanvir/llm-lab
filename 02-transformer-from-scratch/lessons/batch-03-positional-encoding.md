# Batch 03 - Positional Encoding

## The Problem

Transformers do not process tokens sequentially.

There is no hidden state like:

RNN:

previous token
|
hidden state
|
next token


Attention sees all tokens together.

Therefore:

"The cat sat"

and

"The sat cat"

would have the same token information.

---

## Solution

Add position information to every token vector.

The transformer input becomes:

token embedding

+

positional encoding

=

final input representation


---

## Sinusoidal Encoding

The original Transformer paper uses sine and cosine functions.

Different dimensions use different frequencies.

This creates a unique pattern for every position.

---

## Current Pipeline

We now have:

text

|

tokenizer

|

token ids

|

embedding vectors

|

add positional encoding

|

Transformer input


---

## Next Batch

Batch-4:

Softmax.

Softmax converts raw scores into probabilities.

It becomes the probability engine inside attention.
