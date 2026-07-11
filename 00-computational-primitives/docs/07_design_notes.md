# Phase-0 Design Notes

## Philosophy

This repository is intentionally educational rather than optimized.

The objective is not to compete with NumPy, PyTorch, or JAX.

The objective is to understand **why** these libraries are designed the way
they are.

Every implementation should be simple enough to read in one sitting and
mathematically faithful enough to explain the underlying concept.

---

# Bottom-Up Learning

Many machine learning courses begin with high-level APIs.

For example:

```python
model = Transformer(...)
loss.backward()
optimizer.step()
```

Although productive, this approach hides nearly all of the mathematics.

This repository follows the opposite philosophy.

We begin with the smallest computational building blocks and gradually build
larger systems from them.

The dependency hierarchy is:

```text
Arithmetic

↓

Linear Algebra

↓

Probability

↓

Automatic Differentiation

↓

Neural Networks

↓

Transformers

↓

Large Language Models
```

Each layer depends only on the concepts below it.

---

# Why Pure Python?

The implementations in Phase-0 avoid deep learning frameworks whenever
possible.

This has several advantages:

- Every algorithm can be inspected line by line.
- Debugging is straightforward.
- Mathematical equations map directly to code.
- There is no hidden magic.

The disadvantage is performance.

Pure Python is significantly slower than optimized numerical libraries.

This tradeoff is intentional.

Understanding comes before optimization.

---

# Code Organization

The repository is organized into independent components.

```text
src/
```

contains the implementation.

```text
tests/
```

contains unit and integration tests.

```text
examples/
```

demonstrates how each primitive is used.

```text
docs/
```

explains the mathematical ideas behind the implementation.

```text
benchmarks/
```

provides simple performance comparisons with optimized libraries.

Each directory has a single responsibility.

---

# Testing Philosophy

Every computational primitive should satisfy three properties.

1. Correctness

The implementation should produce mathematically correct results.

2. Readability

The code should clearly reflect the underlying equations.

3. Composability

Individual primitives should combine naturally into larger systems.

This mirrors the design philosophy of production machine learning frameworks.

---

# Performance Philosophy

Performance is deliberately a secondary concern.

For example, matrix multiplication implemented in pure Python is much slower
than BLAS or CUDA kernels.

That is expected.

Phase-0 emphasizes:

- clarity
- correctness
- mathematical intuition

Later phases will introduce optimized implementations while preserving the
same conceptual model.

---

# Transition to Phase-1

Phase-1 begins where Phase-0 ends.

Instead of isolated mathematical primitives, we will implement the components
needed to train neural networks.

These include:

- trainable parameters
- tensor operations
- activation functions
- linear layers
- loss functions
- optimizers
- mini-batch training
- automatic parameter updates

By the end of Phase-1, the repository will resemble a miniature deep learning
framework.

---

# Long-Term Roadmap

The complete learning journey is designed as a sequence of increasingly
powerful systems.

```text
Phase-0
Computational Primitives

↓

Phase-1
Mini Deep Learning Framework

↓

Phase-2
Neural Network Library

↓

Phase-3
Transformer Architecture

↓

Phase-4
Character-Level GPT

↓

Phase-5
Modern LLM Features
```

Each phase builds directly upon the previous one.

No abstraction is introduced before its underlying mathematics has been
implemented and understood.

---

# Final Goal

By the end of the complete series, you should be able to read the source code
of a production-grade Transformer implementation and recognize every major
component.

The transition from mathematical equations to production code should feel
incremental rather than mysterious.

That is the guiding principle of this repository.