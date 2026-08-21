# Batch 03 — Speculative Decoding

## Learning Objective

Understand how a small draft model makes a large model faster —
with provably unchanged output.

---

# The Bottleneck

Autoregressive decoding (phase 04) produces one token per pass
over the weights. For big models each pass is dominated by
*reading the weights from memory*, not by arithmetic. The GPU
mostly idles.

Key insight: if we could evaluate several positions in one pass,
it would cost almost the same as one position — matrix multiplies
with more rows are nearly free.

---

# Draft, Then Verify

```
1. DRAFT:   a tiny model greedily proposes k tokens   (k cheap passes)
2. VERIFY:  the big model scores prompt + proposals    (1 pass, all positions)
3. COMMIT:  keep the longest agreeing prefix; where they first
            disagree, take the big model's token
4. BONUS:   if all k agreed, the same pass scores one extra
            position — a free token
```

The target's per-position outputs play the role of the referee:
any proposal it disagrees with is replaced by its own preference,
so the final sequence is **exactly** what the target alone would
have generated. Verification is lossless.

(This module implements the greedy/deterministic case. The
sampled version rejects with adjusted probabilities so the output
distribution also matches exactly — same skeleton, stochastic
referee.)

---

# The Economics

Let `a` = acceptance rate, `k` = proposals per step:

```
tokens per target pass ≈ a*k + 1      (accepted + bonus/correction)
overhead               ≈ k * cost(draft) per pass
```

* Draft usually right: large speedups (2-3x in practice).
* Draft usually wrong: ~1 token per pass plus wasted draft
  compute — a mild slowdown, never a wrong answer.

The draft only needs to be *usually* right, never exactly right.

---

# The Simulation

`src/systems/speculative.py` runs draft/target pairs and reports
acceptance and tokens-per-pass:

```
acceptance rate      : 62.9%
tokens/target pass   : 3.44
target passes needed : 9          (vs 30 for plain greedy)
```

The tests verify the central claim three ways: perfect draft
(full speedup), always-wrong draft (correct output, no speedup),
and mixed draft (correct output, partial speedup).
