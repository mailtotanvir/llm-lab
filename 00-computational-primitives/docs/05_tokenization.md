# Tokenization

Computers do not understand language.

They understand numbers.

Tokenization converts text into numerical identifiers that can be processed by
a neural network.

---

# Text to Tokens

Example:

```text
The cat sat.
```

becomes

```text
["The", "cat", "sat", "."]
```

Each token receives an integer identifier.

```text
"The" → 145

"cat" → 923

"sat" → 511

"." → 18
```

The model never receives words directly.

It receives only token IDs.

---

# Character Tokenization

Every character becomes a token.

Example:

```text
hello
```

becomes

```text
h

e

l

l

o
```

Advantages:

- simple
- no unknown words

Disadvantages:

- very long sequences

---

# Word Tokenization

Entire words become tokens.

Example:

```text
machine learning
```

becomes

```text
["machine", "learning"]
```

Advantages:

- intuitive
- shorter sequences

Disadvantages:

- enormous vocabularies
- unknown words

---

# Subword Tokenization

Modern language models typically use subword tokenization.

Example:

```text
unbelievable
```

may become

```text
un

believ

able
```

This balances vocabulary size and sequence length.

Popular algorithms include:

- Byte Pair Encoding (BPE)
- WordPiece
- SentencePiece

---

# Vocabulary

A tokenizer maintains a mapping

```text
token

↓

integer ID
```

Example:

```text
hello → 15339

world → 1917
```

The vocabulary is fixed during model training.

---

# Unknown Tokens

If a token is missing,

the tokenizer may produce

```text
<UNK>
```

Modern subword tokenizers dramatically reduce unknown words.

---

# Embedding Lookup

After tokenization,

each token ID indexes an embedding table.

```text
Token IDs

↓

Embedding Table

↓

Dense Vectors
```

These vectors become the input to the Transformer.

---

# Complete Pipeline

```text
Raw Text

↓

Tokenizer

↓

Token IDs

↓

Embeddings

↓

Positional Encoding

↓

Transformer
```

Tokenization is therefore the bridge between human language and numerical
computation.