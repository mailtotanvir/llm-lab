import numpy as np
import pytest

from systems.speculative import (
    GreedySpeculativeDecoder,
    greedy_target_only,
)


def constant_model(vocab, preference_fn):
    """Deterministic model: preference_fn(token) -> preferred next token."""

    def target(tokens):
        scores = np.zeros((len(tokens), vocab))
        for pos, token in enumerate(tokens):
            scores[pos, preference_fn(token)] = 10.0
        return scores

    def draft(tokens):
        scores = np.zeros(vocab)
        scores[preference_fn(tokens[-1])] = 10.0
        return scores

    return target, draft


def test_output_identical_when_draft_matches_target():
    vocab = 6
    target, draft = constant_model(vocab, lambda t: (t + 1) % vocab)

    spec = GreedySpeculativeDecoder(draft, target, k=4)
    speculative = spec.generate([0], num_tokens=20)
    reference = greedy_target_only(target, [0], num_tokens=20)

    assert speculative == reference
    assert spec.stats.acceptance_rate == 1.0


def test_all_acceptances_yield_bonus_token():
    vocab = 6
    target, draft = constant_model(vocab, lambda t: (t + 1) % vocab)

    spec = GreedySpeculativeDecoder(draft, target, k=4)
    spec.generate([0], num_tokens=20)

    # Every step accepts k proposals plus one bonus token.
    assert spec.stats.tokens_per_target_pass == pytest.approx(5.0)
    assert spec.stats.target_passes == 4  # 20 tokens / 5 per pass


def test_output_identical_when_draft_always_wrong():
    vocab = 6
    target, _ = constant_model(vocab, lambda t: (t + 1) % vocab)

    def bad_draft(tokens):
        scores = np.zeros(vocab)
        scores[(tokens[-1] + 3) % vocab] = 10.0  # never agrees
        return scores

    spec = GreedySpeculativeDecoder(bad_draft, target, k=4)
    speculative = spec.generate([0], num_tokens=15)
    reference = greedy_target_only(target, [0], num_tokens=15)

    assert speculative == reference
    assert spec.stats.acceptance_rate == 0.0
    # One token (the correction) per target pass — no faster than
    # plain greedy decoding.
    assert spec.stats.tokens_per_target_pass == pytest.approx(1.0)


def test_partial_acceptance_mixed():
    vocab = 8
    pattern = [1, 2, 3, 4]
    target, _ = constant_model(vocab, lambda t: pattern[t % len(pattern)])

    def sometimes_wrong_draft(tokens):
        scores = np.zeros(vocab)
        preferred = pattern[tokens[-1] % len(pattern)]
        if tokens[-1] == 3:
            preferred = (preferred + 1) % vocab  # disagrees after token 3
        scores[preferred] = 10.0
        return scores

    spec = GreedySpeculativeDecoder(sometimes_wrong_draft, target, k=4)
    speculative = spec.generate([1], num_tokens=25)
    reference = greedy_target_only(target, [1], num_tokens=25)

    assert speculative == reference
    assert 0.0 < spec.stats.acceptance_rate < 1.0
    assert spec.stats.tokens_per_target_pass > 1.0


def test_exact_token_count_respected():
    vocab = 4
    target, draft = constant_model(vocab, lambda t: (t + 1) % vocab)
    spec = GreedySpeculativeDecoder(draft, target, k=8)

    generated = spec.generate([0], num_tokens=7)
    assert len(generated) == 7


def test_invalid_k_rejected():
    target, draft = constant_model(4, lambda t: t)
    with pytest.raises(ValueError):
        GreedySpeculativeDecoder(draft, target, k=0)


def test_empty_prompt_rejected():
    target, draft = constant_model(4, lambda t: t)
    spec = GreedySpeculativeDecoder(draft, target, k=2)
    with pytest.raises(ValueError, match="prompt"):
        spec.generate([], num_tokens=5)
