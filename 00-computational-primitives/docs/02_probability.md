# Probability Foundations

Large language models are probability models.

Given previous tokens, the model predicts the probability of every possible
next token.

Conceptually:

```text
P(next token | previous tokens)
```

The model does not predict a single answer.

Instead, it predicts an entire probability distribution.

---

# Logits

Neural networks produce raw numerical scores called logits.

Example:

```text
[3.2, 1.1, -0.8]
```

These are not probabilities.

They can be any real numbers.

---

# Softmax

Softmax converts logits into a valid probability distribution.

Properties:

- every probability is positive
- probabilities sum to one
- larger logits receive larger probabilities

Example:

```text
Logits

[3.2, 1.1, -0.8]

↓

Softmax

[0.86, 0.12, 0.02]
```

Every language model performs this step before choosing the next token.

---

# Sampling

After probabilities are computed, a decoding strategy chooses the next token.

Common methods include:

- greedy decoding
- temperature sampling
- top-k sampling
- top-p (nucleus) sampling

These strategies determine how deterministic or creative the generated text
will be.

---

# Entropy

Entropy measures uncertainty.

```text
H(X) = -Σ p(x) log p(x)
```

Low entropy means:

- confident prediction

High entropy means:

- many equally likely possibilities

Entropy is a central concept in information theory.

---

# Cross Entropy

Cross entropy compares two probability distributions.

Typically:

- true distribution
- predicted distribution

Training minimizes cross entropy.

Conceptually:

```text
Loss

=

-Σ y log(p)
```

Lower cross entropy indicates better predictions.

---

# KL Divergence

KL divergence measures how different two probability distributions are.

```text
DKL(P || Q)
```

Applications include:

- reinforcement learning
- knowledge distillation
- model alignment
- variational inference

---

# Temperature

Temperature modifies model confidence.

Lower temperature:

- sharper distribution
- more deterministic outputs

Higher temperature:

- flatter distribution
- more diverse outputs

---

# Connection to LLMs

A transformer ultimately performs:

```text
Context

↓

Logits

↓

Softmax

↓

Probability Distribution

↓

Sampling

↓

Next Token
```

Understanding probability is essential for understanding language model
generation.