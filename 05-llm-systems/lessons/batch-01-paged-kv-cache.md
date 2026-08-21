# Batch 01 — Paged KV Cache

## Learning Objective

Understand how operating-system paging solves the KV cache's
memory fragmentation problem — the core idea behind vLLM.

---

# The Problem With Per-Sequence Caches

Batch 01 of phase 04 gave each sequence one contiguous cache sized
for its maximum length. In production this fails:

* Request lengths are unknown in advance, so buffers must be
  sized for the worst case.
* A request generating 10 tokens wastes a 2000-slot buffer.
* Memory sits idle while requests queue — the cache cannot hand
  unused slots to anyone else.

This is classic **internal fragmentation**, and operating systems
solved it decades ago with paging.

---

# Paging the Cache

Split physical cache memory into fixed-size **blocks**. Each
sequence keeps a **block table** mapping its logical token
positions to physical blocks, allocated only as positions fill:

```
logical:     [t0 t1 t2 t3 | t4 t5 t6 t7 | t8 t9 .. ]
block table: [ block 7    | block 3     | block 5   ]
```

Consequences:

* A sequence holds only blocks it actually fills.
* Waste is bounded at one partial block per sequence —
  at most ``block_size - 1`` slots, ever.
* Physical blocks become an allocatable pool shared by all
  concurrent requests.

---

# Prefix Sharing and Copy-on-Write

Two sequences that share a prompt (beam search candidates,
n-sample generation, repeated system prompts) can share the
prompt's blocks directly:

```
beam A: [shared prompt blocks] -> private blocks...
beam B: [shared prompt blocks] -> private blocks...
```

The subtlety: if the shared block is only partially filled and
one sequence appends into it, the write must not be visible to
the other. **Copy-on-write** gives the writing sequence a private
copy of the partial block first — full blocks never need copying
because appends go to a fresh block.

---

# Implementation

`src/systems/paged_kv_cache.py`:

* `create / append / get / free` — per-sequence lifecycle
* `fork(parent, child)` — share blocks (beam search)
* copy-on-write on shared partial blocks during `append`
* `fragmentation()` — bounded waste accounting
* raises `CacheFullError` when the block pool is exhausted,
  which is the scheduling signal to preempt a request

Demo (`PYTHONPATH=src python -m systems.paged_kv_cache`):

```
seq 1: length 6, blocks 2, free 6, fragmentation 2
after fork: seq 2 blocks 2, free 6      <- sharing costs nothing
after COW append: free 5               <- private copy only when written
shared prefix identical: True
```
