# Automatic Differentiation

Automatic differentiation allows a computer to compute derivatives
automatically.

Every modern deep learning framework depends on this idea.

Examples include:

- PyTorch
- TensorFlow
- JAX

---

# Why Gradients?

Training means adjusting parameters to reduce error.

Suppose a model predicts

```text
ŷ
```

and the true answer is

```text
y
```

The loss measures the prediction error.

```text
Loss = L(ŷ, y)
```

We want to know:

> How should each parameter change to reduce the loss?

The answer is provided by gradients.

---

# Computational Graph

Every mathematical operation becomes a graph node.

Example:

```text
z = x * y + x
```

creates

```text
x ----*

      \
       multiply ----+

      /             |

y ----              +---- z

x ------------------+
```

The graph records how every value depends on previous values.

---

# Forward Pass

During the forward pass,

the graph computes numerical values.

Example:

```text
x = 2

y = 3

z = x*y + x

z = 8
```

---

# Backward Pass

After computing the final result,

the graph is traversed backwards.

Each node applies the chain rule.

Gradients accumulate until every parameter receives

```text
dLoss/dParameter
```

---

# Chain Rule

Suppose

```text
z = f(g(x))
```

Then

```text
dz/dx

=

dz/dg

×

dg/dx
```

The chain rule is the mathematical engine behind deep learning.

---

# Reverse-Mode Automatic Differentiation

Neural networks contain

- millions of parameters

but only

- one loss value.

Reverse-mode differentiation computes gradients efficiently by propagating
information backwards from the loss.

This is why it is used in nearly every deep learning framework.

---

# Gradient Accumulation

Each operation contributes to the final gradient.

If multiple computation paths depend on the same variable,

their gradient contributions are added together.

This is why frameworks accumulate gradients rather than overwrite them.

---

# Training Loop

A typical optimization cycle is

```text
Forward Pass

↓

Compute Loss

↓

Backward Pass

↓

Parameter Update

↓

Repeat
```

---

# Connection to LLMs

Training a language model repeats this cycle billions of times.

Every parameter update ultimately depends on automatic differentiation.

Without autodiff,

modern deep learning would be practically impossible.