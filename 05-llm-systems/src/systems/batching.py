"""
Static vs Continuous Batching
=============================

How a serving engine keeps the GPU busy.

Static Batching
---------------
A batch of N requests is formed, prefilled, and decoded together
until the LAST request finishes. Finished requests keep occupying
slots (padding): the GPU computes their forward passes anyway.

    request A: ████████░░░░░░░░  done at step 8, runs to step 16
    request B: ████████████████  done at step 16

    (█ useful work, ░ wasted padding)

Continuous Batching
-------------------
At every decode step:

1. finished requests leave the batch, freeing slots
2. waiting requests join immediately (prefill, then decode)

Requests no longer wait for a batch boundary, and no slot computes
a dead request. This is the core idea behind vLLM/Orca-style
serving engines and the main reason for their throughput gains.

Cost: the per-step batch is ragged, so the engine must handle
variable shapes, per-sequence cache state, and scheduling logic —
exactly the machinery in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Request:
    """A single generation request.

    Attributes
    ----------
    request_id : int
    num_tokens : int
        Total tokens the request will produce (unknown to the
        scheduler; the "model" reveals completion one step at a
        time, as in real serving).
    """

    request_id: int
    num_tokens: int
    generated: int = 0

    @property
    def done(self) -> bool:
        return self.generated >= self.num_tokens


@dataclass
class BatchStats:
    """Simulated accounting for one scheduling policy."""

    steps: int = 0
    slots_computed: int = 0                 # batch_size * steps
    useful_tokens: int = 0                  # tokens actually generated
    completions: list[tuple[int, int]] = field(default_factory=list)  # (request_id, step)

    @property
    def utilization(self) -> float:
        """Fraction of computed slots that produced a real token."""
        if self.slots_computed == 0:
            return 0.0
        return self.useful_tokens / self.slots_computed

    @property
    def throughput(self) -> float:
        """Useful tokens per decode step."""
        if self.steps == 0:
            return 0.0
        return self.useful_tokens / self.steps


def run_static_batch(requests: list[Request], batch_size: int) -> BatchStats:
    """
    Static batching: fill a batch, decode until every member is
    done, then start the next batch.
    """
    stats = BatchStats()
    queue = list(requests)

    while queue:
        batch = queue[:batch_size]
        del queue[: len(batch)]

        while not all(request.done for request in batch):
            stats.steps += 1
            stats.slots_computed += len(batch)
            for request in batch:
                if not request.done:
                    request.generated += 1
                    stats.useful_tokens += 1
                    if request.done:
                        stats.completions.append((request.request_id, stats.steps))

    return stats


def run_continuous_batch(
    requests: list[Request],
    batch_size: int,
) -> BatchStats:
    """
    Continuous batching: finished requests leave at each step and
    waiting requests join immediately.
    """
    stats = BatchStats()
    queue = list(requests)
    running: list[Request] = []

    while queue or running:
        # Admit waiting requests into freed slots.
        while queue and len(running) < batch_size:
            running.append(queue.pop(0))

        stats.steps += 1
        stats.slots_computed += len(running)

        for request in running:
            request.generated += 1
            stats.useful_tokens += 1
            if request.done:
                stats.completions.append((request.request_id, stats.steps))

        running = [request for request in running if not request.done]

    return stats


if __name__ == "__main__":
    lengths = [4, 20, 6, 12, 3, 18, 9, 15]
    batch_size = 4

    static_requests = [Request(i, n) for i, n in enumerate(lengths)]
    continuous_requests = [Request(i, n) for i, n in enumerate(lengths)]

    static = run_static_batch(static_requests, batch_size)
    continuous = run_continuous_batch(continuous_requests, batch_size)

    print(f"{len(lengths)} requests, lengths {lengths}, batch size {batch_size}\n")
    print(f"{'policy':<12}{'steps':>6}{'slots':>7}{'tokens':>8}{'util':>7}{'tok/step':>9}")
    for name, stats in (("static", static), ("continuous", continuous)):
        print(
            f"{name:<12}{stats.steps:>6}{stats.slots_computed:>7}"
            f"{stats.useful_tokens:>8}{stats.utilization:>7.1%}"
            f"{stats.throughput:>9.2f}"
        )
