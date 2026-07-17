# Batch 15 - Sampling and Generation

## Training vs Generation

Training:

The model sees:

previous tokens

and learns:

next token


Generation:

The model receives:

a starting prompt

and repeatedly predicts the next token.


---

## Autoregressive Generation

Example:

Prompt:

"The"


Step 1:

"The" -> " "

Step 2:

"The " -> "c"

Step 3:

"The c" -> "a"

Step 4:

"The ca" -> "t"


The generated token becomes part of the next input.


---

## Sampling

The model outputs logits.

Example:

[
2.1,
0.5,
-1.2
]


Softmax converts logits into probabilities.

Then:

- greedy decoding chooses highest probability
- sampling chooses randomly according to probabilities


---

## Temperature

Temperature controls randomness.

Low temperature:

- predictable
- focused


High temperature:

- creative
- random


---

## Phase-3 Complete

Implemented:

✓ Tokenization

✓ Embeddings

✓ Positional Encoding

✓ Attention

✓ Multi-head Attention

✓ Feed Forward Network

✓ Residual Connections

✓ Layer Normalization

✓ Transformer Block

✓ Mini Decoder

✓ Character Dataset

✓ Generation Pipeline


---

## Next Phase

Phase-4:

LLM Training Systems

Topics:

- proper training loop
- loss functions
- metrics
- evaluation
- callbacks
- checkpointing
- learning rate scheduling

Now these abstractions have a real reason to exist.
