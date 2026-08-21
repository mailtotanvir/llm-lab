"""
Speculative Decoding
====================

Generating several tokens per target-model pass.

The Idea
--------
Large models run one token at a time and are bottlenecked by
memory bandwidth, not arithmetic. A small "draft" model — cheap to
run, often 10-100x smaller — can propose the next few tokens, and
the big "target" model can verify all of them in a single forward
pass:

    draft:   proposes  [a, b, c, d]
    target:  prefers   [a, b, x, .]      one pass, all positions
                         ^ accept, accept, mismatch -> correct to x

Verification is exact: the output always matches what the target
model alone would have produced (shown here for greedy decoding).

The Economics
-------------
* acceptance high: ~k tokens per target pass -> large speedup
* acceptance low:  wasted draft compute, target still does one
  pass per step -> mild slowdown (1 + k * cost_draft / cost_target)

So the draft only needs to be "usually right", never exactly right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A "model" maps a token sequence to next-token logits.
DraftModel = "callable[[list[int]], np.ndarray]"
# The target model scores EVERY position in one forward pass,
# returning logits of shape (len(tokens), vocab_size).
TargetModel = "callable[[list[int]], np.ndarray]"


@dataclass
class SpeculativeStats:
    """Accounting for one generation run."""

    tokens_generated: int = 0
    target_passes: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens_proposed == 0:
            return 0.0
        return self.draft_tokens_accepted / self.draft_tokens_proposed

    @property
    def tokens_per_target_pass(self) -> float:
        if self.target_passes == 0:
            return 0.0
        return self.tokens_generated / self.target_passes


class GreedySpeculativeDecoder:
    """
    Speculative decoding with greedy (deterministic) verification.

    Parameters
    ----------
    draft_model : callable
        Cheap model: tokens -> next-token logits (vocab_size,).
    target_model : callable
        Big model: tokens -> per-position logits (len, vocab_size).
        Assumed to score all positions in one forward pass.
    k : int
        Number of tokens the draft proposes per step.
    """

    def __init__(self, draft_model: TargetModel, target_model: TargetModel, k: int = 4):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.draft_model = draft_model
        self.target_model = target_model
        self.k = k
        self.stats = SpeculativeStats()

    def generate(self, prompt: list[int], num_tokens: int) -> list[int]:
        """
        Generate ``num_tokens`` tokens after ``prompt``, guaranteed
        identical to greedy decoding with the target model alone.
        """
        if not prompt:
            raise ValueError("prompt must contain at least one token")

        tokens = list(prompt)
        generated: list[int] = []

        while len(generated) < num_tokens:
            # 1. DRAFT: propose up to k continuations, greedily.
            draft_context = list(tokens)
            proposals: list[int] = []
            for _ in range(self.k):
                if len(generated) + len(proposals) >= num_tokens:
                    break
                proposal = int(np.argmax(self.draft_model(draft_context)))
                proposals.append(proposal)
                draft_context.append(proposal)

            if not proposals:
                break

            # 2. VERIFY: one target pass over prompt + proposals.
            # Its output at position m-1+i predicts the token at slot i.
            scores = self.target_model(tokens + proposals)
            m = len(tokens)

            accepted = 0
            correction: int | None = None
            for i, proposal in enumerate(proposals):
                target_choice = int(np.argmax(scores[m - 1 + i]))
                if target_choice == proposal:
                    accepted += 1
                else:
                    correction = target_choice
                    break

            self.stats.target_passes += 1
            self.stats.draft_tokens_proposed += len(proposals)
            self.stats.draft_tokens_accepted += accepted

            # 3. COMMIT: accepted prefix (+ correction or bonus token).
            tokens.extend(proposals[:accepted])
            generated.extend(proposals[:accepted])
            committed = accepted

            if correction is not None:
                tokens.append(correction)
                generated.append(correction)
                committed += 1
            elif accepted == len(proposals):
                # All proposals agreed: the target pass also scores
                # one position beyond them — a free bonus token.
                bonus = int(np.argmax(scores[m - 1 + len(proposals)]))
                tokens.append(bonus)
                generated.append(bonus)
                committed += 1

            self.stats.tokens_generated += committed

        return generated[:num_tokens]


def greedy_target_only(target_model: TargetModel, prompt: list[int], num_tokens: int) -> list[int]:
    """Reference: greedy decoding with the target model alone."""
    tokens = list(prompt)
    for _ in range(num_tokens):
        scores = target_model(tokens)
        tokens.append(int(np.argmax(scores[-1])))
    return tokens[len(prompt) :]


if __name__ == "__main__":
    vocab = 8
    rng = np.random.default_rng(0)

    # A toy "language": each token deterministically prefers a
    # pattern the draft mostly knows.
    pattern = [1, 2, 3, 4, 5, 6]

    def target_model(tokens: list[int]) -> np.ndarray:
        scores = np.zeros((len(tokens), vocab))
        for pos in range(len(tokens)):
            preferred = pattern[tokens[pos] % len(pattern)]
            scores[pos, preferred] = 10.0
        return scores

    def draft_model(tokens: list[int]) -> np.ndarray:
        scores = np.zeros(vocab)
        preferred = pattern[tokens[-1] % len(pattern)]
        scores[preferred] = 10.0
        # The draft occasionally disagrees with the target.
        if len(tokens) % 7 == 6:
            scores[(preferred + 1) % vocab] = 20.0
        return scores

    prompt = [1]

    spec = GreedySpeculativeDecoder(draft_model, target_model, k=4)
    speculative = spec.generate(prompt, num_tokens=30)
    reference = greedy_target_only(target_model, prompt, num_tokens=30)

    print("speculative:", speculative)
    print("reference  :", reference)
    print("identical  :", speculative == reference)
    print(f"acceptance rate      : {spec.stats.acceptance_rate:.1%}")
    print(f"tokens/target pass   : {spec.stats.tokens_per_target_pass:.2f}")
    print(f"target passes needed : {spec.stats.target_passes}")
