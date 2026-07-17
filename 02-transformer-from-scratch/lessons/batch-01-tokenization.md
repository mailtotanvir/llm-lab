# Batch 01 - Tokenization

## Why Tokenization?

Neural networks operate on numbers.

Language begins as text.

Therefore:

text
 |
tokens
 |
integer ids
 |
vectors

The transformer never sees words directly.

It sees numerical representations of tokens.

---

## Vocabulary

A vocabulary creates a mapping:

token -> integer id

Example:

hello -> 0
world -> 1

The vocabulary allows text to be converted into numbers.

---

## Encoder

The encoder converts text into token IDs.

Example:

"hello world"

becomes:

[0, 1]

---

## Decoder

The decoder converts token IDs back into text.

Example:

[0, 1]

becomes:

"hello world"

---

## Why this matters for LLMs

The complete LLM pipeline begins:

text
 |
tokenizer
 |
token ids
 |
embedding vectors
 |
transformer blocks
 |
next token prediction

The tokenizer is the bridge between human language and neural computation.

---

## Next Batch

Batch-2:

Embedding Layer.

The token IDs will become dense vectors that the Transformer can process.
