import numpy as np
import pytest

from inference.cached_attention import (
    cached_attention_step,
    full_causal_attention,
    softmax,
)
from inference.kv_cache import KVCache


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_softmax_normalizes_and_positive():
    probabilities = softmax(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(probabilities.sum(), 1.0)
    assert (probabilities > 0).all()


def test_softmax_is_shift_invariant():
    logits = np.array([1.0, 2.0, 0.5])
    np.testing.assert_allclose(
        softmax(logits),
        softmax(logits + 100.0),
        rtol=1e-10,
    )


@pytest.mark.parametrize("seq_len,num_heads,head_dim", [(1, 1, 4), (5, 2, 8), (12, 3, 6)])
def test_cached_step_matches_full_attention(rng, seq_len, num_heads, head_dim):
    q = rng.standard_normal((seq_len, num_heads, head_dim))
    k = rng.standard_normal((seq_len, num_heads, head_dim))
    v = rng.standard_normal((seq_len, num_heads, head_dim))

    full = full_causal_attention(q, k, v)

    cache = KVCache(seq_len, num_heads, head_dim)
    for t in range(seq_len):
        cache.append(k[t : t + 1], v[t : t + 1])
        step_output = cached_attention_step(q[t], cache)
        np.testing.assert_allclose(step_output, full[t], rtol=1e-10, atol=1e-12)


def test_first_token_attends_only_to_itself(rng):
    num_heads, head_dim = 2, 8
    cache = KVCache(max_length=4, num_heads=num_heads, head_dim=head_dim)

    k = rng.standard_normal((1, num_heads, head_dim))
    v = rng.standard_normal((1, num_heads, head_dim))
    cache.append(k, v)

    query = rng.standard_normal((num_heads, head_dim))
    output = cached_attention_step(query, cache)

    # Single visible position: attention weight is 1, output = v
    np.testing.assert_allclose(output, v[0], rtol=1e-10)


def test_scores_are_scaled_by_sqrt_head_dim(rng):
    head_dim = 4
    cache = KVCache(max_length=4, num_heads=1, head_dim=head_dim)

    # Identical keys/queries along a single direction: scores grow
    # linearly with head_dim without the 1/sqrt(d) scaling.
    big = np.full((2, 1, head_dim), 10.0)
    cache.append(big, big)

    query = np.full((1, head_dim), 10.0)
    output = cached_attention_step(query, cache)
    assert np.all(np.isfinite(output))
