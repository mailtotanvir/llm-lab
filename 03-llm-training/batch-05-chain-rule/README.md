# Batch 05 - Chain Rule

## Goal

Understand why backpropagation works by implementing the Chain Rule
on a simple computation graph.

The batch compares two approaches:

1. Symbolic differentiation
2. Backpropagation using local derivatives

Both produce identical gradients.

## Repository Layout

batch-05-chain-rule/

    src/
        chain_rule.py

    tests/
        test_chain_rule.py

    lessons/
        batch-05-chain-rule.md

## Run

python src/chain_rule.py

## Test

python -m pytest -q

## Learning Outcomes

After completing this batch you should understand

- the Chain Rule
- local derivatives
- upstream gradients
- downstream gradients
- why automatic differentiation works
