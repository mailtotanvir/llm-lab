"""
Paged KV Cache
==============

Operating-system style paging applied to the KV cache, the idea
behind vLLM.

The Problem
-----------
A per-sequence contiguous cache reserves ``max_length`` slots up
front. Two sequences generating 10 tokens each still hog buffers
sized for 2000, and internal fragmentation wastes the unused
slots. Real serving traffic makes this worse: request lengths are
not known in advance.

The Solution
------------
Split physical cache memory into fixed-size blocks (pages) and
give each sequence a block table mapping its logical positions to
physical blocks:

    logical:  [t0 t1 t2 t3 t4 t5 t6 ...]
                |  ......|   |  ......
    block table:  block 7    block 3   (allocated on demand)

* A sequence only holds blocks it actually fills.
* Fragmentation is bounded at one partial block per sequence.
* Two sequences sharing a prefix can share its blocks
  (beam search, n-sample generation, prefix caching).
"""

from __future__ import annotations

import numpy as np


class CacheFullError(RuntimeError):
    """No free physical blocks remain to grow a sequence."""


class PagedKVCache:
    """
    Block-paged KV cache shared by many sequences.

    Parameters
    ----------
    num_blocks : int
        Total physical blocks available.
    block_size : int
        Tokens per block.
    num_heads, head_dim : int
        Attention geometry.
    """

    def __init__(self, num_blocks: int, block_size: int, num_heads: int, head_dim: int):
        for name, value in (
            ("num_blocks", num_blocks),
            ("block_size", block_size),
            ("num_heads", num_heads),
            ("head_dim", head_dim),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim

        # Physical storage: (num_blocks, block_size, num_heads, head_dim)
        self._storage_k = np.zeros((num_blocks, block_size, num_heads, head_dim))
        self._storage_v = np.zeros((num_blocks, block_size, num_heads, head_dim))

        self._free_blocks: list[int] = list(range(num_blocks))

        # seq_id -> list of physical block ids
        self._block_tables: dict[int, list[int]] = {}
        # seq_id -> tokens stored so far
        self._lengths: dict[int, int] = {}
        # physical block -> number of sequences referencing it
        self._refcounts: dict[int, int] = {}

    # ------------------------------------------------------------- state

    @property
    def free_blocks(self) -> int:
        return len(self._free_blocks)

    def has_sequence(self, seq_id: int) -> bool:
        return seq_id in self._block_tables

    def length(self, seq_id: int) -> int:
        self._require(seq_id)
        return self._lengths[seq_id]

    def _require(self, seq_id: int) -> None:
        if seq_id not in self._block_tables:
            raise KeyError(f"unknown sequence {seq_id}")

    # ------------------------------------------------------------ create

    def create(self, seq_id: int) -> None:
        if seq_id in self._block_tables:
            raise ValueError(f"sequence {seq_id} already exists")
        self._block_tables[seq_id] = []
        self._lengths[seq_id] = 0

    # ------------------------------------------------------------ append

    def append(self, seq_id: int, keys: np.ndarray, values: np.ndarray) -> None:
        """
        Append key/value vectors for one or more tokens.

        Parameters
        ----------
        keys, values : (new_tokens, num_heads, head_dim)
        """
        self._require(seq_id)
        if keys.shape != values.shape:
            raise ValueError("keys and values must have identical shapes")

        for i in range(keys.shape[0]):
            self._append_one(seq_id, keys[i], values[i])

    def _append_one(self, seq_id: int, key: np.ndarray, value: np.ndarray) -> None:
        length = self._lengths[seq_id]
        offset = length % self.block_size

        if offset == 0:
            # Need a block for this position: allocate one.
            block = self._allocate(seq_id)
        else:
            block = self._block_tables[seq_id][-1]
            if self._refcounts[block] > 1:
                # Copy-on-write: never mutate a block another sequence sees.
                block = self._copy_on_write(seq_id, block)

        self._storage_k[block, offset] = key
        self._storage_v[block, offset] = value
        self._lengths[seq_id] += 1

    def _allocate(self, seq_id: int) -> int:
        if not self._free_blocks:
            raise CacheFullError("paged KV cache exhausted: no free blocks")
        block = self._free_blocks.pop()
        self._block_tables[seq_id].append(block)
        self._refcounts[block] = 1
        return block

    def _copy_on_write(self, seq_id: int, block: int) -> int:
        """Give ``seq_id`` a private copy of a shared partial block."""
        if not self._free_blocks:
            raise CacheFullError("paged KV cache exhausted during copy-on-write")
        new_block = self._free_blocks.pop()
        self._storage_k[new_block] = self._storage_k[block]
        self._storage_v[new_block] = self._storage_v[block]

        self._refcounts[block] -= 1
        self._refcounts[new_block] = 1
        self._block_tables[seq_id][-1] = new_block
        return new_block

    # ------------------------------------------------------- sharing/fork

    def fork(self, parent_id: int, child_id: int) -> None:
        """
        Create a new sequence sharing all of the parent's blocks.

        This is how beam search or n-best sampling serves many
        candidates for (almost) one candidate's memory price. If
        either sequence later appends into a shared *partial*
        block, copy-on-write gives it a private copy first.
        """
        self._require(parent_id)
        if child_id in self._block_tables:
            raise ValueError(f"sequence {child_id} already exists")

        self._block_tables[child_id] = list(self._block_tables[parent_id])
        self._lengths[child_id] = self._lengths[parent_id]
        for block in self._block_tables[child_id]:
            self._refcounts[block] += 1

    # ------------------------------------------------------------ access

    def get(self, seq_id: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Materialize the sequence's keys and values as contiguous
        arrays, gathering blocks through the block table.
        """
        self._require(seq_id)
        length = self._lengths[seq_id]

        keys = np.empty((length, self.num_heads, self.head_dim))
        values = np.empty((length, self.num_heads, self.head_dim))

        for pos in range(length):
            block = self._block_tables[seq_id][pos // self.block_size]
            offset = pos % self.block_size
            keys[pos] = self._storage_k[block, offset]
            values[pos] = self._storage_v[block, offset]

        return keys, values

    # ------------------------------------------------------------- free

    def free(self, seq_id: int) -> None:
        """Release a sequence's blocks once no sequence uses them."""
        self._require(seq_id)
        for block in self._block_tables[seq_id]:
            self._refcounts[block] -= 1
            if self._refcounts[block] == 0:
                del self._refcounts[block]
                self._free_blocks.append(block)
        del self._block_tables[seq_id]
        del self._lengths[seq_id]

    # ---------------------------------------------------------- metrics

    def fragmentation(self) -> int:
        """
        Wasted slots: unfilled positions in each sequence's last
        block. Bounded by ``block_size - 1`` per live sequence,
        regardless of how long sequences grow.
        """
        waste = 0
        for length in self._lengths.values():
            if length % self.block_size:
                waste += self.block_size - (length % self.block_size)
        return waste

    def blocks_used(self, seq_id: int) -> int:
        self._require(seq_id)
        return len(self._block_tables[seq_id])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cache = PagedKVCache(num_blocks=8, block_size=4, num_heads=1, head_dim=2)

    cache.create(1)
    cache.append(1, rng.standard_normal((6, 1, 2)), rng.standard_normal((6, 1, 2)))
    print(f"seq 1: length {cache.length(1)}, blocks {cache.blocks_used(1)}, "
          f"free {cache.free_blocks}, fragmentation {cache.fragmentation()}")

    cache.fork(1, 2)
    print(f"after fork: seq 2 blocks {cache.blocks_used(2)}, free {cache.free_blocks}")

    cache.append(2, rng.standard_normal((1, 1, 2)), rng.standard_normal((1, 1, 2)))
    print(f"after COW append: free {cache.free_blocks}, "
          f"seq1 len {cache.length(1)}, seq2 len {cache.length(2)}")

    keys_a, _ = cache.get(1)
    keys_b, _ = cache.get(2)
    np.testing.assert_array_equal(keys_b[:6], keys_a)
    print("shared prefix identical: True")
