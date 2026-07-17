# Batch 02 - Embedding Layer

## Problem

Token IDs are discrete numbers.

Example:

cat -> 25

dog -> 91

The number itself has no meaning.

The model needs continuous vectors that can represent relationships.

---

## Embedding Matrix

An embedding layer stores a matrix:

vocabulary_size x embedding_dimension

Example:

10000 x 256

Each row represents one token.

The row index is the token ID.

---

## Lookup Operation

For a token:

25

the embedding layer retrieves:

embedding_matrix[25]

The result is a dense vector:

[
0.12,
-0.31,
0.88,
...
]

This vector is the numerical representation used by the neural network.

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

vectors


The transformer operates on vectors, not text.

---

## Important Concept

The embedding layer is a learned lookup table.

During training:

- useful token relationships move closer together
- unrelated tokens move apart

The model learns a geometric representation of language.

---

## Next Batch

Batch-3:

Positional Encoding.

Transformers use attention instead of recurrence.

Because of this, the model needs explicit information about token order.
