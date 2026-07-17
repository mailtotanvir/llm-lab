# Batch 02 - Cross Entropy Gradient

## Goal

Derive and verify the gradient of the Softmax + Cross Entropy loss from first principles.

Rather than memorizing

```
dL/dz = softmax(z) - y
```

we implement both

- analytical differentiation
- numerical finite-difference approximation

and show that they agree.

## Files

```
batch-02-cross-entropy-gradient/

src/
    gradient.py

tests/
    test_gradient.py

lessons/
    batch-02-cross-entropy-gradient.md
```

## Run

```bash
python src/gradient.py
```

## Test

```bash
pytest -q
```

## Expected Learning Outcomes

- Understand why Cross Entropy works.
- Understand why gradients drive learning.
- Learn numerical gradient checking.
- Prepare for full backpropagation.
