# 00 — Computational Primitives

> *"Don't use PyTorch until you understand why PyTorch exists."*

This repository is the mathematical foundation of the **LLM Lab**.

The goal is **not** to build another deep learning framework.

The goal is to understand every computational building block behind modern
Large Language Models by implementing it from first principles.

No hidden abstractions.

No magic.

Every equation becomes code.

---

# Philosophy

Most ML courses teach you how to **use** libraries.

This repository teaches you how those libraries are built.

Every algorithm is implemented manually before comparing against NumPy or
PyTorch.

Whenever possible we answer three questions:

1. What mathematical object are we manipulating?
2. Why does this algorithm work?
3. Where is it used inside an LLM?

---

# Repository Structure

```
00-computational-primitives/

src/
    primitives/
        vector.py
        matrix.py
        tensor.py
        statistics.py
        probability.py
        autodiff.py
        attention.py
        tokenizer.py
        embeddings.py
        positional_encoding.py
        utils.py

tests/

examples/

benchmarks/

docs/
```

---

# Learning Path

The repository is intentionally organized in the same order that modern LLMs
are built.

```
Vectors
    ↓
Matrices
    ↓
Tensors
    ↓
Statistics
    ↓
Probability
    ↓
Automatic Differentiation
    ↓
Neural Networks
    ↓
Attention
    ↓
Embeddings
    ↓
Transformers
```

Each module builds directly on the previous one.

---

# Design Principles

## 1. Pure Python First

Implement everything using standard Python.

Only after the implementation is complete do we compare against NumPy.

---

## 2. Every Line Should Be Explainable

If a line cannot be explained mathematically,
it probably should not exist.

---

## 3. Small Building Blocks

Large software is composed of small,
well-tested computational primitives.

Every file should be understandable in one sitting.

---

## 4. Learning > Performance

Correctness is more important than speed.

Optimization comes later.

---

## 5. Test Everything

Every algorithm has corresponding unit tests.

If an implementation changes,
the mathematics should still hold.

---

# Modules

## vector.py

Fundamental vector algebra.

Topics include

- vector addition
- subtraction
- scaling
- dot product
- norms
- cosine similarity
- projections
- distances

---

## matrix.py

Linear algebra from scratch.

Topics include

- transpose
- multiplication
- determinant
- inverse
- LU decomposition
- QR decomposition
- eigenvalues

---

## tensor.py

Generalization of vectors and matrices.

Topics include

- tensor shapes
- indexing
- reshaping
- broadcasting
- transpose
- tensor contraction

---

## statistics.py

Statistics used throughout machine learning.

Topics include

- mean
- variance
- covariance
- correlation
- entropy
- cross entropy
- KL divergence

---

## probability.py

Probability distributions and sampling.

Topics include

- Bernoulli
- Binomial
- Gaussian
- Softmax
- LogSoftmax
- Temperature sampling
- Top-k
- Top-p

---

## autodiff.py

A miniature automatic differentiation engine.

Topics include

- computational graphs
- gradients
- chain rule
- backward propagation

This is conceptually similar to micrograd, but implemented from scratch.

---

## attention.py

Self-attention from first principles.

Topics include

- Query
- Key
- Value
- scaled dot-product attention
- masking
- causal masking
- multi-head attention

---

## tokenizer.py

Text becomes numbers.

Topics include

- whitespace tokenization
- character tokenization
- byte pair encoding
- miniature SentencePiece

---

## embeddings.py

Represent words as vectors.

Topics include

- one-hot vectors
- embedding lookup
- similarity
- nearest neighbors

---

## positional_encoding.py

Inject order into sequences.

Topics include

- sinusoidal encoding
- RoPE
- ALiBi

---

# Examples

Every module includes runnable examples.

```
python examples/01_vectors.py

python examples/05_attention.py

python examples/06_embeddings.py
```

Examples print intermediate calculations instead of hiding them.

---

# Benchmarks

Implementations are compared against NumPy.

The benchmark answers questions such as

- Is our implementation correct?
- How much slower is pure Python?
- Where does NumPy gain its speed?

---

# Development Rules

- Python 3.11+
- Type hints everywhere
- Docstrings for every public function
- No unnecessary dependencies
- Prefer readability over cleverness
- Every public function has unit tests

---

# Suggested Workflow

For each module:

1. Read the mathematical background.
2. Implement the algorithm.
3. Write unit tests.
4. Compare against NumPy.
5. Explore the example program.
6. Benchmark performance.

---

# Expected Outcome

By the end of Phase 0 you should be comfortable implementing, from memory,

- vector algebra
- matrix algebra
- tensor manipulation
- probability distributions
- automatic differentiation
- self-attention
- embeddings
- positional encodings

These are the computational primitives that underpin modern deep learning
frameworks and transformer-based language models.

The remaining phases of the LLM Lab will build directly on this foundation.