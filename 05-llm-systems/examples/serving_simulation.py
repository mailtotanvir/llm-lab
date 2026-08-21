"""
End-to-end example: a miniature LLM serving engine simulation.

Combines the three systems techniques of this phase:

1. paged KV cache        — memory management
2. continuous batching   — scheduling
3. speculative decoding  — per-request speedup

Run from 05-llm-systems:

    PYTHONPATH=src python examples/serving_simulation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from systems.batching import Request, run_continuous_batch, run_static_batch
from systems.paged_kv_cache import PagedKVCache
from systems.speculative import GreedySpeculativeDecoder, greedy_target_only


def demo_paged_cache() -> None:
    print("1. Paged KV cache")
    print("-----------------")

    rng = np.random.default_rng(0)
    cache = PagedKVCache(num_blocks=8, block_size=4, num_heads=1, head_dim=2)

    # Two requests with a shared system prompt.
    cache.create(1)
    cache.append(1, rng.standard_normal((5, 1, 2)), rng.standard_normal((5, 1, 2)))
    cache.fork(1, 2)
    cache.append(2, rng.standard_normal((3, 1, 2)), rng.standard_normal((3, 1, 2)))

    print(f"request 1: {cache.length(1)} tokens, {cache.blocks_used(1)} blocks")
    print(f"request 2: {cache.length(2)} tokens, {cache.blocks_used(2)} blocks")
    print(f"shared prefix saved {cache.blocks_used(1)} blocks "
          f"(only free-block cost: COW)")
    print(f"free blocks: {cache.free_blocks}/8, wasted slots: {cache.fragmentation()}\n")


def demo_batching() -> None:
    print("2. Static vs continuous batching")
    print("--------------------------------")

    lengths = [3, 20, 5, 14, 2, 18, 7, 11, 4, 16]
    batch_size = 4

    static = run_static_batch(
        [Request(i, n) for i, n in enumerate(lengths)], batch_size
    )
    continuous = run_continuous_batch(
        [Request(i, n) for i, n in enumerate(lengths)], batch_size
    )

    for name, stats in (("static", static), ("continuous", continuous)):
        print(f"{name:<12} steps={stats.steps:>3}  slots={stats.slots_computed:>4}  "
              f"utilization={stats.utilization:>5.1%}  "
              f"throughput={stats.throughput:.2f} tok/step")

    speedup = static.slots_computed / continuous.slots_computed
    print(f"continuous batching computed {speedup:.2f}x fewer slots for the "
          f"same {static.useful_tokens} tokens\n")


def make_models(vocab: int):
    pattern = [1, 2, 3, 4, 5, 6]

    def target(tokens: list[int]) -> np.ndarray:
        scores = np.zeros((len(tokens), vocab))
        for pos, token in enumerate(tokens):
            scores[pos, pattern[token % len(pattern)]] = 10.0
        return scores

    def draft(tokens: list[int]) -> np.ndarray:
        scores = np.zeros(vocab)
        preferred = pattern[tokens[-1] % len(pattern)]
        scores[preferred] = 10.0
        if tokens[-1] == 4:  # draft occasionally disagrees
            scores[(preferred + 1) % vocab] = 20.0
        return scores

    return target, draft


def demo_speculative() -> None:
    print("3. Speculative decoding")
    print("-----------------------")

    target, draft = make_models(vocab=8)
    spec = GreedySpeculativeDecoder(draft, target, k=4)

    prompt = [1]
    speculative = spec.generate(prompt, num_tokens=30)
    reference = greedy_target_only(target, prompt, num_tokens=30)

    print(f"output matches plain greedy decoding: {speculative == reference}")
    print(f"acceptance rate: {spec.stats.acceptance_rate:.1%}")
    print(f"tokens per target pass: {spec.stats.tokens_per_target_pass:.2f} "
          f"(plain greedy: 1.00)")
    print(f"target passes: {spec.stats.target_passes} instead of 30")


if __name__ == "__main__":
    print("LLM Serving Simulation")
    print("======================\n")
    demo_paged_cache()
    demo_batching()
    demo_speculative()
