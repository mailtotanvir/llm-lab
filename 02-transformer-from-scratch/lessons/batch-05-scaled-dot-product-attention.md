# Batch 05 - Scaled Dot Product Attention

## The Core Transformer Equation

The Transformer is built around:

Attention(Q,K,V)

=

softmax(QK^T / sqrt(dk))V


---

## Query, Key, Value

Every token is represented as three vectors:

Query:

"What am I looking for?"


Key:

"What information do I contain?"


Value:

"What information should I provide?"


---

## Step 1: Similarity Scores

Compute:

QK^T


This measures how much each token should attend to other tokens.


Example:

token A compared with:

token A -> high score

token B -> low score


---

## Step 2: Scaling

Divide by:

sqrt(dk)


Why?

Large vector dimensions create large dot products.

Scaling keeps values numerically stable.


---

## Step 3: Softmax

Convert scores into probabilities.

Example:

Before:

[4.2, 1.1, 0.5]


After:

[0.91, 0.04, 0.05]


These are attention weights.


---

## Step 4: Weighted Values

Multiply:

attention weights

times

values


The output is a new representation containing information from related tokens.


---

## Transformer Pipeline

Current progress:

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

attention


---

## Next Batch

Batch-6:

Attention Masking.

We will make attention causal so GPT cannot look into future tokens.
