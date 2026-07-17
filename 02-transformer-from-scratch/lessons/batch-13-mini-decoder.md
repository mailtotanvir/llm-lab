# Batch 13 - Mini Decoder

## From Transformer Block To Language Model

A Transformer block only creates better token representations.

A language model needs to predict tokens.

Therefore we add:

Transformer output

|

Linear projection

|

Vocabulary scores


---

## GPT Architecture

A decoder-only GPT model contains:

Token embeddings

+

Positional encoding

+

Transformer blocks

+

Vocabulary output head


---

## Prediction

The model receives:

"The cat"


and produces probabilities:

"sat" -> high probability

"dog" -> lower probability


---

## Current Architecture

Implemented:

text

|

tokenizer

|

token ids

|

embedding

|

position encoding

|

Transformer blocks

|

vocabulary logits


---

## Next Batch

Batch-14:

Character GPT.

We will train the first tiny GPT model on a real text dataset.
