# Linear Algebra Foundations

Linear algebra is the language of machine learning.

Every embedding, attention score, activation, parameter, and prediction is
ultimately represented as vectors and matrices.

Understanding modern AI begins with understanding linear algebra.

---

# Vectors

A vector is an ordered collection of numbers.

Example:

```text
v = [1, 2, 3]
```

Geometrically, a vector represents a point or direction in space.

In machine learning, vectors commonly represent:

- token embeddings
- image features
- hidden states
- model parameters

---

# Vector Addition

Two vectors of equal dimension are added element-wise.

```text
[1,2,3] + [4,5,6]
=
[5,7,9]
```

Vector addition combines information.

---

# Scalar Multiplication

Multiplying a vector by a scalar scales every element.

```text
2 × [1,2,3]
=
[2,4,6]
```

---

# Dot Product

The dot product measures similarity between vectors.

```text
a · b = Σ ai bi
```

Example:

```text
[1,2,3] · [4,5,6]

=

1×4 + 2×5 + 3×6

=

32
```

The dot product appears throughout modern AI.

Examples include:

- attention scores
- cosine similarity
- retrieval systems
- projections

---

# Vector Norm

The norm is the length (magnitude) of a vector.

```text
||v|| = √(v · v)
```

Example:

```text
[3,4]

||

= 5
```

Norms are used for:

- normalization
- similarity search
- optimization

---

# Matrices

A matrix is a rectangular table of numbers.

Example:

```text
A =

1 2
3 4
```

A matrix represents a linear transformation.

Applying a matrix to a vector transforms that vector.

```text
y = Ax
```

Every neural network layer performs matrix multiplication.

---

# Matrix Addition

Matrices with identical shapes are added element-wise.

```text
1 2      5 6
3 4  +   7 8

=

6  8
10 12
```

---

# Matrix Multiplication

Matrix multiplication combines linear transformations.

Each output element is computed using a row-column dot product.

```text
Cij = Σ Aik Bkj
```

This operation dominates nearly every modern AI workload.

---

# Why GPUs Matter

GPUs excel because matrix multiplication is massively parallel.

Thousands of independent multiply-add operations can execute simultaneously.

This is why deep learning frameworks rely heavily on:

- GPUs
- CUDA
- TPUs
- optimized BLAS libraries

---

# Connection to LLMs

Every transformer repeatedly performs operations such as:

```text
Embedding

↓

Matrix Multiplication

↓

Attention

↓

Feed Forward Layer

↓

Prediction
```

Linear algebra is therefore the computational foundation of large language models.