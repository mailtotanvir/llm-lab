# Batch 02 - Cross Entropy Gradient

## Learning Objective

In Batch 01 we learned how Cross Entropy measures prediction quality.

In this batch we answer the more important question:

> How does the loss tell the model what to change?

The answer is the gradient.

For a model that produces logits

```
z
```

Softmax converts them into probabilities

```
p = softmax(z)
```

Cross entropy computes

```
L = -log(p_correct)
```

During backpropagation we need

```
dL/dz
```

After differentiating both the softmax and the logarithm, an elegant simplification appears:

```
dL/dz = p - y
```

where

- p = predicted probabilities
- y = one-hot encoded target

This result is one of the most important equations in deep learning.

---

## Why is this beautiful?

Notice that the gradient depends only on

- what the model predicted
- what the correct answer is

Nothing more.

The complicated derivatives completely disappear.

This makes training both mathematically elegant and computationally efficient.

---

## Why Gradient Checking?

Whenever implementing a new operation manually, we want confidence that the derivative is correct.

Instead of trusting ourselves, we compare

Analytical Gradient

```
p - y
```

against

Numerical Gradient

```
(f(x+h)-f(x-h))
----------------
      2h
```

If both agree, our implementation is almost certainly correct.

Modern deep learning libraries use this exact idea when developing new operators.

---

## Key Takeaways

✓ Softmax converts logits into probabilities.

✓ Cross entropy measures prediction error.

✓ The combined derivative simplifies to

```
softmax(logits) - target
```

✓ Numerical gradient checking validates analytical derivatives.

✓ This gradient is the signal propagated backwards through every neural network.

---

## Looking Ahead

So far we have computed

```
Loss
↓
Gradient wrt Logits
```

The next question is

> How does this gradient flow backwards through a neural network?

The next batch introduces backpropagation through a Linear layer, which is the foundation of every Transformer.
