# Batch 04 - Computational Graph

## Learning Objective

Until now, we have viewed a neural network as a sequence of mathematical operations.

In reality, every modern deep learning framework represents a model as a **computation graph**.

A computation graph is a directed graph where:

- Nodes perform computations.
- Edges carry tensors between computations.

For example:

    Input
      |
      ▼
    Linear
      |
      ▼
     ReLU
      |
      ▼
    Linear
      |
      ▼
CrossEntropyLoss

During inference we execute the graph from top to bottom.

During training we traverse the graph in reverse.

---

## Why a Graph?

Imagine implementing gradients manually for every possible neural network.

This quickly becomes impossible.

Instead, each node knows two things:

- how to compute its forward output
- how to compute its backward gradient

The training engine simply walks through the graph.

It doesn't need to know whether the node is:

- Linear
- Attention
- LayerNorm
- Softmax
- ReLU

Every node follows the same interface.

---

## Forward Pass

Forward execution answers:

"What is the output?"

Execution order:

Input

↓

Linear

↓

ReLU

↓

Linear

↓

Loss

Each node stores information needed later for backpropagation.

---

## Backward Pass

Backward execution answers:

"How should each parameter change?"

Execution order:

Loss

↓

Linear

↓

ReLU

↓

Linear

↓

Input

Notice that the graph itself does not compute gradients.

Each node computes its own local derivative.

The graph only controls execution order.

---

## Connection to Autograd

PyTorch builds a computation graph dynamically.

TensorFlow builds one statically (or traces one).

In both cases, the graph is simply a dependency structure.

Autograd performs a reverse traversal and asks every node to compute:

    backward(upstream_gradient)

The returned gradient becomes the input for the previous node.

---

## Why This Matters

Once you understand computation graphs, a Transformer becomes much less mysterious.

A Transformer is simply a larger graph containing:

- Linear projections
- Matrix multiplication
- Softmax
- Residual connections
- LayerNorm
- Feed Forward networks

Training is nothing more than reverse traversal through that graph.

---

## Key Takeaways

✓ Every neural network is a computation graph.

✓ Forward pass follows graph order.

✓ Backward pass follows reverse graph order.

✓ Every operation implements both forward() and backward().

✓ Autograd is fundamentally a graph traversal algorithm.
