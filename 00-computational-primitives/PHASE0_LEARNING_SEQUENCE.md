# Phase-0 Learning Sequence: Computational Primitives

## Goal

Build an intuitive connection between mathematical foundations and the
computational building blocks used inside modern LLMs.

The objective is not to memorize implementations.

The objective is to understand:

Mathematical concept
        |
        v
Computational primitive
        |
        v
Neural network operation
        |
        v
LLM component


---

# Learning Sequence


## 1. Linear Algebra Foundations

Study:

- Vector operations
- Matrix operations
- Linear transformations
- Matrix multiplication
- Norms and similarity

Understand the connection:

Vectors and matrices are the language used to represent
data, parameters, embeddings, and neural network transformations.


---

## 2. Tensor Computation

Study:

- Higher dimensional arrays
- Tensor indexing
- Tensor operations
- Broadcasting concepts

Understand the connection:

Neural networks operate on tensors rather than simple vectors
and matrices.


---

## 3. Probability and Information Theory

Study:

- Probability distributions
- Softmax
- Logits
- Entropy
- Cross entropy
- KL divergence

Understand the connection:

LLMs are probability models that predict distributions over
possible next tokens.


---

## 4. Automatic Differentiation

Study:

- Computational graphs
- Forward pass
- Backward pass
- Chain rule
- Gradient accumulation

Understand the connection:

Training neural networks is the repeated process of computing
gradients and updating parameters.


---

## 5. Tokenization and Representation

Study:

- Tokenization
- Vocabulary
- Token IDs
- Embeddings
- Positional information

Understand the connection:

Human language is converted into numerical representations
before entering a Transformer.


---

## 6. Attention Mechanism

Study:

- Query, Key, Value
- Dot-product attention
- Scaling
- Softmax weighting
- Contextual representations
- Multi-head attention concepts

Understand the connection:

Attention is the mechanism that allows models to dynamically
select relevant information from context.


---

## 7. Integrating the Concepts

After studying individual primitives, connect them together:

Text

    |
    v

Tokenizer

    |
    v

Embeddings

    |
    v

Attention

    |
    v

Probability distribution

    |
    v

Next token prediction


Understand how simple mathematical operations combine into
a Transformer architecture.


---

# Practice Philosophy

Do not only read the implementation.

For each primitive:

1. Understand the mathematical definition.
2. Read the implementation.
3. Run the examples.
4. Modify the code.
5. Reproduce the idea without looking at the source.

The goal is developing intuition, not memorizing code.


---

# Phase-0 Completion Criteria

Before moving to Phase-1, you should be able to explain and implement:

- Vector and matrix operations
- Softmax and probability transformations
- Basic automatic differentiation
- Token representation pipeline
- Self-attention computation

At that point, the Transformer architecture becomes a natural
composition of known pieces rather than a collection of abstractions.


---

# Future Lab Strategy

Labs will be created after completing each phase.

Each lab will validate the complete phase through a meaningful
end-to-end project.

Labs will not be isolated exercises.

They will demonstrate that the concepts from the phase can be
combined into a working system.
