# Batch 06 - Causal Masking

## The Problem

Regular attention allows:

every token

to see

every other token


For language generation this is wrong.

The model would see future words.

---

## GPT Requirement

During training:

Input:

The cat sat


Prediction:

The -> cat

The cat -> sat


The first token cannot see:

cat

or

sat


---

## Causal Mask

The mask creates a triangular pattern:

1 0 0

1 1 0

1 1 1


A token can only attend to itself and previous tokens.

---

## Implementation

Blocked positions receive:

-inf


After softmax:

exp(-inf) = 0


Therefore:

future tokens receive zero attention weight.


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

position encoding

|

masked attention


---

## Next Batch

Batch-7:

Self Attention Module.

We will package the attention mathematics into a reusable neural network component.
