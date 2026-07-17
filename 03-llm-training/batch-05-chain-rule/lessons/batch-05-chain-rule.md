# Batch 05 - The Chain Rule

## Learning Objective

This batch explains the single mathematical idea that makes
backpropagation possible.

Rather than differentiating an entire neural network directly,
we differentiate one operation at a time.

Those local derivatives are multiplied together using the
Chain Rule.

This is exactly how PyTorch, TensorFlow and JAX compute gradients.

---

## Example Computation Graph

We define

    a = 3x
    b = a + 5
    L = b²

The forward graph becomes

    x
    │
    ▼
 Multiply by 3
    │
    ▼
    Add 5
    │
    ▼
   Square
    │
    ▼
    Loss

---

## Forward Pass

Given

    x = 2

we compute

    a = 6
    b = 11
    L = 121

Every intermediate value is stored.

These saved values are called the computation graph cache.

Modern frameworks save these tensors automatically.

---

## Backward Pass

Starting from the loss,

    dL/dL = 1

we compute local derivatives.

Square

    dL/db = 2b

Addition

    db/da = 1

Multiply

    da/dx = 3

Applying the Chain Rule,

    dL/dx

=

    dL/db

×

    db/da

×

    da/dx

=

22 × 1 × 3

=

66

---

## Local vs Global Derivatives

Every node only knows its own derivative.

For example,

Square knows

    dL/db

Multiply knows

    da/dx

Neither node knows the complete equation.

The global derivative emerges automatically as gradients flow
backwards through the graph.

---

## Why This Scales

A GPT model contains billions of parameters.

Nobody derives one gigantic equation.

Instead,

- every operation computes a local gradient
- gradients are propagated backwards
- the chain rule combines them automatically

The mathematics is identical to this tiny example.

Only the graph becomes much larger.

---

## Key Takeaways

✓ Backpropagation is repeated application of the Chain Rule.

✓ Every operation computes only a local derivative.

✓ Global gradients emerge automatically.

✓ Computation graphs make automatic differentiation possible.

✓ This idea scales from one equation to trillion-parameter models.
