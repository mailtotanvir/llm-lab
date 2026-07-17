# Batch 14 - Character GPT

## The First Training Dataset

Large language models learn:

given previous tokens

predict the next token


For character GPT:

token = character


Example:

Input:

"The c"


Target:

"he c"


---

## Dataset Construction

A text file becomes:

characters

|

integer IDs

|

training sequences


Example:

text:

abcde


input:

abc


target:

bcd


---

## Why Character Level?

Advantages:

- simplest tokenizer
- no vocabulary engineering
- easy to understand


Disadvantages:

- longer sequences
- less efficient


Modern GPT models use subword tokenization.


---

## Current Pipeline

text

|

character tokenizer

|

token ids

|

Mini GPT

|

next character prediction


---

## Next Batch

Batch-15:

Sampling and generation.

The trained model will generate new text.
