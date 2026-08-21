# Batch 03 — Sampling Decoders

## Learning Objective

Understand how a raw logit vector becomes a token choice, and the
trade-offs between greedy decoding, temperature sampling, top-k,
and top-p (nucleus) sampling.

---

# From Logits to Token

The model outputs one score per vocabulary entry (logits). Decoding
strategy decides which index becomes the next token.

## Greedy

```
token = argmax(logits)
```

Deterministic and cheap, but open-ended generation with greedy
decoding tends to degenerate into repetition loops.

---

# Temperature

Temperature-scaled softmax:

```
p_i = exp(logit_i / T) / sum_j exp(logit_j / T)
```

* T -> 0: distribution collapses onto the argmax (greedy limit)
* T = 1: the model's raw distribution
* large T: distribution flattens toward uniform

Low temperature is "safe and boring"; high temperature is "creative
and unhinged". The stability trick from training still applies:
subtract the max logit before exponentiating.

---

# Truncated Sampling

Sampling from the full distribution risks landing on terrible
tokens that nonetheless have nonzero probability.

## Top-k

Keep only the k highest-probability tokens, set the rest to -inf,
renormalize. Fixed set size regardless of how sharp or flat the
distribution is — that is also its weakness.

## Top-p (Nucleus)

Keep the smallest set of tokens whose cumulative probability
reaches p. The set adapts:

* a confident distribution (one token at 0.95) keeps almost nothing
* a flat distribution keeps many tokens

Nucleus sampling is the default choice in most modern APIs for
this reason.

## Order of Operations

The engine's pipeline is:

```
logits -> top-k filter -> top-p filter -> temperature -> sample
```

Filtering first, then applying temperature, keeps the kept set
independent of T.

---

# Reproducibility

All samplers accept a `numpy.random.Generator`. Seeding the
generator makes generation reproducible — the same seed and the
same logits always produce the same token sequence.
