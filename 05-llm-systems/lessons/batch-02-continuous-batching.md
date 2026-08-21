# Batch 02 — Continuous Batching

## Learning Objective

Understand why static batching wastes most of the GPU during LLM
serving and how continuous (iteration-level) scheduling fixes it.

---

# Static Batching

The obvious serving design: form a batch of N requests, prefill,
decode together, and finish the batch when the LAST request is
done.

```
request A: ██████░░░░░░░░░░  done at step 6, forced to run to 16
request B: ████████████████  done at step 16
                 (█ useful, ░ padding)
```

Two sources of waste:

1. **Padding**: finished requests still occupy a batch slot; the
   GPU runs their forward passes and throws the output away.
2. **Batch-boundary queuing**: a waiting request cannot start
   until the entire batch retires, no matter how early slots free
   up.

With realistic length distributions, utilization of 30-60% is
common — the majority of compute is discarded.

---

# Continuous Batching

Schedule at every decode step (iteration-level scheduling):

```
step:    1  2  3  4  5  6  7  8 ...
slot 1:  A  A  A  A  A  A  C  C     A finishes -> C admitted
slot 2:  B  B  B  B  B  B  B  B
```

1. Finished requests leave the batch immediately.
2. Waiting requests are prefilled into freed slots immediately.

Requests no longer wait for batch boundaries, and no slot computes
a dead request.

---

# The Simulation

`src/systems/batching.py` simulates both policies and measures:

* **utilization** = useful tokens / computed slots
* **throughput** = useful tokens / decode step

Demo output for 8 requests (lengths 4..20), batch size 4:

```
policy       steps  slots  tokens   util tok/step
static          38    152      87  57.2%     2.29
continuous      27     87      87 100.0%     3.22
```

Same tokens, ~41% less compute. The gap widens as the length
distribution spreads — precisely the case in real traffic.

---

# The Price

The per-step batch is now ragged: shapes change every step, each
sequence has its own cache state, and the scheduler must decide
who runs, who waits, and who gets preempted when the paged cache
(batch 01) reports `CacheFullError`. This scheduling complexity —
not the math — is what engines like vLLM and Orca actually sell.
