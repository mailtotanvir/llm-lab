# Batch 07 - Self Attention Module

## From Mathematics To Architecture

Previous batches implemented:

Attention(Q,K,V)

as a mathematical operation.

Now we package it into a reusable component.

---

## Self Attention

Every token creates:

Query

Key

Value


The projections are learned:

Q = XWq

K = XWk

V = XWv


---

## Meaning

Query:

"What information do I need?"


Key:

"What information do I contain?"


Value:

"What information should I pass?"


---

## Self Attention Flow

Input:

token vectors


|

Linear projection


|

Queries, Keys, Values


|

QK transpose


|

Scale


|

Softmax


|

Weighted Values


|

Output vectors


---

## Why This Matters

This is the core computation inside every GPT model.

A GPT with billions of parameters is mostly:

many attention blocks

+

feed forward networks

stacked together.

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

self attention


---

## Next Batch

Batch-8:

Multi Head Attention.

Instead of one attention mechanism, we create several attention heads that learn different relationships.
