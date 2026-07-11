# Connecting the Computational Primitives to an LLM

Everything implemented in Phase-0 corresponds directly to one component of a
modern Transformer-based language model.

The purpose of this repository is to remove the mystery behind LLMs by
building each computational primitive from scratch before using any deep
learning framework.

---

# The Complete Pipeline

A language model can be viewed as the following sequence of computations.

```text
Raw Text
    │
    ▼
Tokenizer
    │
    ▼
Token IDs
    │
    ▼
Embedding Lookup
    │
    ▼
Positional Encoding
    │
    ▼
Transformer Blocks
    │
    ▼
Logits
    │
    ▼
Softmax
    │
    ▼
Probability Distribution
    │
    ▼
Next Token
```

Every stage of this pipeline is built upon the mathematical concepts from
Phase-0.

---

# Step 1 — Tokenization

The tokenizer converts text into integers.

Example:

```text
"The cat sat"

↓

[105, 821, 418]
```

The neural network never sees the original text.

It only receives numerical token IDs.

Implemented in:

```text
src/primitives/tokenizer.py
```

---

# Step 2 — Embeddings

Each token ID indexes an embedding table.

```text
Token ID

↓

Embedding Matrix

↓

Dense Vector
```

Example:

```text
105

↓

[0.32, -0.81, 1.07, ...]
```

Every token is now represented as a point in a high-dimensional vector space.

Implemented in:

```text
src/primitives/embeddings.py
```

---

# Step 3 — Positional Encoding

Transformers process all tokens simultaneously.

Unlike RNNs, they have no inherent notion of sequence order.

Positional encoding injects information about where each token appears.

```text
Embedding

+

Position Encoding

=

Input Representation
```

Implemented in:

```text
src/primitives/positional_encoding.py
```

---

# Step 4 — Self-Attention

Each token determines which other tokens are important.

The computation is

```text
Attention(Q,K,V)

=

softmax(QKᵀ / √dk)V
```

This produces contextual token representations.

Implemented in:

```text
src/primitives/attention.py
```

---

# Step 5 — Feed-Forward Network

After attention, every token passes through a small neural network.

Conceptually:

```text
Linear

↓

Activation

↓

Linear
```

These layers increase the expressive power of the model.

This component will be implemented in Phase-1.

---

# Step 6 — Prediction

The final hidden representation is projected into vocabulary space.

```text
Hidden State

↓

Linear Projection

↓

Vocabulary Logits
```

Each logit corresponds to one possible next token.

---

# Step 7 — Softmax

The logits become probabilities.

```text
Logits

↓

Softmax

↓

Probability Distribution
```

Example:

```text
cat     0.71
dog     0.18
bird    0.07
tree    0.04
```

Implemented in:

```text
src/primitives/probability.py
```

---

# Step 8 — Sampling

A decoding strategy selects the next token.

Common approaches include:

- Greedy decoding
- Temperature sampling
- Top-k sampling
- Top-p (nucleus) sampling

The selected token is appended to the sequence and the process repeats.

---

# Training

Training follows a different pipeline.

```text
Input Text

↓

Forward Pass

↓

Prediction

↓

Loss

↓

Backward Pass

↓

Gradient Computation

↓

Parameter Update
```

The backward pass is enabled by automatic differentiation.

Implemented conceptually in:

```text
src/primitives/autodiff.py
```

---

# Phase-0 Summary

After completing this repository you should understand:

- Why embeddings are vectors
- Why attention uses dot products
- Why softmax produces probabilities
- How gradients are computed
- Why matrix multiplication dominates AI workloads
- How the mathematical pieces fit together to form a Transformer

At this point, the architecture of a modern language model should no longer
feel like a collection of mysterious boxes. Every box corresponds to a
mathematical operation that you have implemented yourself.

---

# Looking Ahead

Phase-1 builds directly on this foundation.

Instead of using isolated computational primitives, we will construct a tiny
deep learning framework capable of training neural networks.

The progression will be:

```text
Computational Primitives

↓

Tensor Engine

↓

Neural Network Layers

↓

Optimizer

↓

Training Loop

↓

Mini Transformer

↓

Character-Level GPT
```

The goal is to eventually understand an entire GPT implementation from first
principles.