import numpy as np
import pytest

from inference.kv_cache import KVCache


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_cache_starts_empty():
    cache = KVCache(max_length=4, num_heads=2, head_dim=8)
    keys, values = cache.get()
    assert keys.shape == (0, 2, 8)
    assert values.shape == (0, 2, 8)
    assert cache.length == 0
    assert not cache.is_full


def test_append_single_token(rng):
    cache = KVCache(max_length=4, num_heads=2, head_dim=8)
    cache.append(rng.standard_normal((1, 2, 8)), rng.standard_normal((1, 2, 8)))

    keys, values = cache.get()
    assert keys.shape == (1, 2, 8)
    assert cache.length == 1
    assert not cache.is_full


def test_append_multiple_tokens(rng):
    cache = KVCache(max_length=8, num_heads=1, head_dim=4)
    cache.append(rng.standard_normal((3, 1, 4)), rng.standard_normal((3, 1, 4)))
    assert cache.length == 3


def test_append_preserves_order(rng):
    cache = KVCache(max_length=4, num_heads=1, head_dim=2)
    first = np.ones((1, 1, 2))
    second = np.full((1, 1, 2), 2.0)
    cache.append(first, first)
    cache.append(second, second)

    keys, _ = cache.get()
    np.testing.assert_array_equal(keys[0], first[0])
    np.testing.assert_array_equal(keys[1], second[0])


def test_overflow_raises(rng):
    cache = KVCache(max_length=2, num_heads=1, head_dim=2)
    cache.append(rng.standard_normal((2, 1, 2)), rng.standard_normal((2, 1, 2)))
    with pytest.raises(ValueError, match="overflow"):
        cache.append(rng.standard_normal((1, 1, 2)), rng.standard_normal((1, 1, 2)))
    assert cache.is_full


def test_reset_clears_cache(rng):
    cache = KVCache(max_length=4, num_heads=1, head_dim=2)
    cache.append(rng.standard_normal((2, 1, 2)), rng.standard_normal((2, 1, 2)))
    cache.reset()
    assert cache.length == 0
    keys, _ = cache.get()
    assert keys.shape[0] == 0


def test_mismatched_shapes_rejected(rng):
    cache = KVCache(max_length=4, num_heads=2, head_dim=8)
    with pytest.raises(ValueError, match="identical"):
        cache.append(rng.standard_normal((1, 2, 8)), rng.standard_normal((2, 2, 8)))
    with pytest.raises(ValueError, match="expected shape"):
        cache.append(rng.standard_normal((1, 4, 8)), rng.standard_normal((1, 4, 8)))


def test_invalid_constructor_arguments():
    with pytest.raises(ValueError):
        KVCache(max_length=0, num_heads=1, head_dim=2)
    with pytest.raises(ValueError):
        KVCache(max_length=4, num_heads=0, head_dim=2)
    with pytest.raises(ValueError):
        KVCache(max_length=4, num_heads=1, head_dim=0)
