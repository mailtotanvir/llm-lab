import numpy as np
import pytest

from systems.paged_kv_cache import CacheFullError, PagedKVCache


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_cache(num_blocks=8, block_size=4, num_heads=1, head_dim=2):
    return PagedKVCache(num_blocks, block_size, num_heads, head_dim)


def test_blocks_allocated_on_demand(rng):
    cache = make_cache()
    cache.create(1)
    assert cache.blocks_used(1) == 0

    cache.append(1, rng.standard_normal((3, 1, 2)), rng.standard_normal((3, 1, 2)))
    assert cache.blocks_used(1) == 1
    assert cache.length(1) == 3

    cache.append(1, rng.standard_normal((2, 1, 2)), rng.standard_normal((2, 1, 2)))
    assert cache.blocks_used(1) == 2  # crossed a block boundary


def test_get_preserves_token_order(rng):
    cache = make_cache()
    keys = rng.standard_normal((9, 1, 2))
    values = rng.standard_normal((9, 1, 2))

    cache.create(1)
    cache.append(1, keys, values)

    out_keys, out_values = cache.get(1)
    np.testing.assert_array_equal(out_keys, keys)
    np.testing.assert_array_equal(out_values, values)


def test_fragmentation_bounded_per_sequence(rng):
    cache = make_cache(block_size=4)
    cache.create(1)
    cache.append(1, rng.standard_normal((13, 1, 2)), rng.standard_normal((13, 1, 2)))
    # 13 tokens -> 4 blocks (16 slots) -> 3 wasted slots
    assert cache.fragmentation() == 3
    assert cache.fragmentation() < cache.block_size


def test_exhaustion_raises(rng):
    cache = make_cache(num_blocks=1, block_size=2)
    cache.create(1)
    cache.append(1, rng.standard_normal((2, 1, 2)), rng.standard_normal((2, 1, 2)))
    with pytest.raises(CacheFullError):
        cache.append(1, rng.standard_normal((1, 1, 2)), rng.standard_normal((1, 1, 2)))


def test_free_returns_blocks(rng):
    cache = make_cache(num_blocks=2, block_size=2)
    cache.create(1)
    cache.append(1, rng.standard_normal((4, 1, 2)), rng.standard_normal((4, 1, 2)))
    assert cache.free_blocks == 0

    cache.free(1)
    assert cache.free_blocks == 2
    assert not cache.has_sequence(1)

    with pytest.raises(KeyError):
        cache.get(1)


def test_fork_shares_blocks(rng):
    cache = make_cache()
    cache.create(1)
    cache.append(1, rng.standard_normal((4, 1, 2)), rng.standard_normal((4, 1, 2)))
    blocks_before = cache.free_blocks

    cache.fork(1, 2)
    # No new blocks: the child shares the parent's entirely.
    assert cache.free_blocks == blocks_before

    keys_1, _ = cache.get(1)
    keys_2, _ = cache.get(2)
    np.testing.assert_array_equal(keys_1, keys_2)


def test_fork_append_full_block_allocates_not_copies(rng):
    cache = make_cache()
    cache.create(1)
    cache.append(1, np.ones((4, 1, 2)), np.ones((4, 1, 2)))  # exactly one full block

    cache.fork(1, 2)
    cache.append(2, np.full((1, 1, 2), 9.0), np.full((1, 1, 2), 9.0))
    # New position -> fresh block; the shared full block is untouched.
    assert cache.length(2) == 5
    keys_1, _ = cache.get(1)
    assert cache.length(1) == 4


def test_copy_on_write_on_shared_partial_block(rng):
    cache = make_cache()
    cache.create(1)
    cache.append(1, np.ones((3, 1, 2)), np.ones((3, 1, 2)))  # partial block

    cache.fork(1, 2)
    free_before = cache.free_blocks

    cache.append(2, np.full((1, 1, 2), 9.0), np.full((1, 1, 2), 9.0))
    # COW: child gets a private copy, parent keeps its partial block.
    assert cache.free_blocks == free_before - 1
    assert cache.length(1) == 3
    assert cache.length(2) == 4

    keys_2, _ = cache.get(2)
    assert keys_2[3, 0, 0] == 9.0


def test_free_after_fork_keeps_shared_blocks(rng):
    cache = make_cache(num_blocks=4, block_size=4)
    cache.create(1)
    cache.append(1, np.ones((4, 1, 2)), np.ones((4, 1, 2)))

    cache.fork(1, 2)
    cache.free(1)
    # Blocks still referenced by seq 2 must not return to the pool.
    assert cache.free_blocks == 3
    assert cache.length(2) == 4

    cache.free(2)
    assert cache.free_blocks == 4


def test_duplicate_create_and_unknown_sequence():
    cache = make_cache()
    cache.create(1)
    with pytest.raises(ValueError, match="already exists"):
        cache.create(1)
    with pytest.raises(KeyError):
        cache.create(2)
        cache.length(99)


def test_invalid_constructor():
    with pytest.raises(ValueError):
        PagedKVCache(0, 4, 1, 2)
    with pytest.raises(ValueError):
        PagedKVCache(4, 0, 1, 2)
