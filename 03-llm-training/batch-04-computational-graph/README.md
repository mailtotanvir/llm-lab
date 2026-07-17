# Batch 04 - Computational Graph

## Goal

Introduce the computation graph abstraction that powers automatic differentiation.

Rather than thinking about "layers", we model a neural network as a directed graph of operations.

## Repository Layout

batch-04-computational-graph/

    src/
        graph.py

    tests/
        test_graph.py

    lessons/
        batch-04-computational-graph.md

## Run

python src/graph.py

## Test

python -m pytest -q

## Learning Outcomes

After completing this batch you should understand:

- What a computation graph is
- Why autograd uses a graph
- Forward vs. backward execution order
- How graph traversal enables automatic differentiation
