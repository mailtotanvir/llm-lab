# Attention

Attention is the core computation behind the Transformer architecture.

Instead of processing tokens sequentially like an RNN, a Transformer allows
every token to determine which previous tokens are most relevant.

This makes long-range dependencies much easier to learn.

---

# The Core Question

For every token, the model asks:

> Which other tokens should I pay attention to?

The answer is computed mathematically using vector similarity.

---

# Query, Key and Value

Every token is projected into three vectors:

```text
Query (Q)

Key (K)

Value (V)
```

These vectors have different purposes.

**Query**

Represents what the current token is looking for.

**Key**

Represents what each token contains.

**Value**

Represents the information that will be passed forward.

---

# Computing Attention Scores

Each query is compared with every key using the dot product.

```text
score = Q · K
```

A larger dot product means stronger similarity.

This produces an attention score matrix.

---

# Scaling

Large dot products can make the softmax function unstable.

Therefore the scores are divided by the square root of the key dimension.

```text
QKᵀ / √dk
```

where:

- Kᵀ is the transpose of K
- dk is the key dimension

---

# Softmax

The scaled scores are converted into probabilities.

```text
weights = softmax(scores)
```

Each row now sums to one.

These values indicate how much attention each token receives.

---

# Weighted Sum

The probabilities are multiplied by the value vectors.

```text
output = weights × V
```

The resulting vectors become contextual representations.

A word no longer represents itself alone.

It now represents itself **in context**.

---

# Complete Formula

The complete self-attention equation is

```text
Attention(Q,K,V)

=

softmax(QKᵀ / √dk)V
```

This single equation is the heart of the Transformer.

---

# Example

Sentence:

```text
The cat sat on the mat.
```

When processing the word:

```text
sat
```

the model may assign attention such as

```text
The   0.05

cat   0.45

sat   0.20

on    0.10

the   0.05

mat   0.15
```

The new representation of **sat** becomes a weighted combination of all these
words.

---

# Causal Attention

Language models generate text from left to right.

Future tokens must remain hidden.

For example,

```text
The cat sat on _____
```

the model may attend to

```text
The
cat
sat
on
```

but it cannot attend to

```text
mat
```

because that token has not yet been generated.

This is implemented using a causal mask.

---

# Multi-Head Attention

Modern Transformers compute several attention operations simultaneously.

Each attention head learns different relationships.

Examples include:

- grammar
- syntax
- long-range references
- semantic similarity
- positional relationships

The outputs are concatenated and projected back into the model dimension.

---

# Complexity

For a sequence of length N,

attention requires approximately

```text
O(N²)
```

operations.

This quadratic complexity motivates newer architectures such as:

- FlashAttention
- Linear Attention
- State Space Models (SSMs)

---

# Connection to LLMs

Every Transformer block follows this pattern:

```text
Embeddings

↓

Positional Encoding

↓

Multi-Head Attention

↓

Residual Connection

↓

Feed Forward Network

↓

Residual Connection

↓

Next Layer
```

Attention is the operation that allows language models to build contextual
representations of text.