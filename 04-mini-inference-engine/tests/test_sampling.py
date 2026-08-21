import numpy as np
import pytest

from inference.sampling import (
    greedy_decode,
    sample,
    sample_with_temperature,
    softmax_with_temperature,
    top_k_filter,
    top_p_filter,
)


def test_greedy_picks_argmax():
    logits = np.array([0.1, 3.0, 2.9])
    assert greedy_decode(logits) == 1


def test_temperature_low_approaches_greedy():
    logits = np.array([1.0, 2.0, 0.0])
    cold = softmax_with_temperature(logits, temperature=0.01)
    assert int(np.argmax(cold)) == 1
    assert cold[1] > 0.999


def test_temperature_high_flattens():
    logits = np.array([1.0, 5.0, 0.0])
    hot = softmax_with_temperature(logits, temperature=100.0)
    assert hot.max() - hot.min() < 0.02


def test_temperature_zero_raises():
    with pytest.raises(ValueError):
        softmax_with_temperature(np.array([1.0, 2.0]), temperature=0.0)


def test_top_k_keeps_only_k_tokens():
    logits = np.array([1.0, 5.0, 4.0, 0.5, 0.1])
    filtered = top_k_filter(logits, k=2)

    kept = np.where(np.isfinite(filtered))[0]
    assert set(kept) == {1, 2}
    assert filtered[0] == -np.inf


def test_top_k_larger_than_vocab_keeps_all():
    logits = np.array([1.0, 2.0])
    filtered = top_k_filter(logits, k=10)
    np.testing.assert_array_equal(filtered, logits)


def test_top_k_invalid():
    with pytest.raises(ValueError):
        top_k_filter(np.array([1.0, 2.0]), k=0)


def test_top_p_keeps_nucleus():
    logits = np.array([4.0, 2.0, 1.0, 0.0])
    filtered = top_p_filter(logits, p=0.9)

    kept = set(np.where(np.isfinite(filtered))[0])
    # Dominant token alone covers ~87% (< 0.9), so token 1 joins the nucleus.
    assert kept == {0, 1}


def test_top_p_one_keeps_everything():
    logits = np.array([1.0, 2.0, 3.0])
    filtered = top_p_filter(logits, p=1.0)
    assert np.isfinite(filtered).all()


def test_top_p_always_keeps_most_likely_token():
    logits = np.array([1.0, 5.0, 0.5])
    filtered = top_p_filter(logits, p=0.01)
    assert np.isfinite(filtered[1])
    assert not np.isfinite(filtered[0])


def test_top_p_invalid():
    with pytest.raises(ValueError):
        top_p_filter(np.array([1.0, 2.0]), p=0.0)
    with pytest.raises(ValueError):
        top_p_filter(np.array([1.0, 2.0]), p=1.5)


def test_sample_with_top_k_never_picks_filtered_tokens():
    rng = np.random.default_rng(0)
    logits = np.array([1.0, 5.0, 0.0, 0.0])

    picks = {
        sample(logits, top_k=1, generator=rng) for _ in range(50)
    }
    assert picks == {1}


def test_sample_is_reproducible_with_seed():
    logits = np.array([1.0, 2.0, 3.0, 2.5])
    picks_a = [
        sample(logits, temperature=1.0, generator=np.random.default_rng(42))
        for _ in range(20)
    ]
    picks_b = [
        sample(logits, temperature=1.0, generator=np.random.default_rng(42))
        for _ in range(20)
    ]
    assert picks_a == picks_b


def test_sample_supports_top_k_and_top_p_together():
    rng = np.random.default_rng(3)
    logits = np.array([5.0, 4.9, 1.0, 0.5, 0.1])
    picks = {
        sample(logits, top_k=2, top_p=0.9, generator=rng) for _ in range(50)
    }
    assert picks <= {0, 1}
