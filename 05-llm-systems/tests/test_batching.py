import pytest

from systems.batching import Request, run_continuous_batch, run_static_batch


def make_requests(lengths):
    return [Request(i, n) for i, n in enumerate(lengths)]


def test_all_tokens_generated():
    lengths = [3, 5, 2]
    for run in (run_static_batch, run_continuous_batch):
        requests = make_requests(lengths)
        stats = run(requests, batch_size=4)
        assert stats.useful_tokens == sum(lengths)
        assert all(request.done for request in requests)


def test_static_runs_until_longest_finishes():
    stats = run_static_batch(make_requests([2, 10]), batch_size=2)
    # Both requests occupy slots for all 10 steps.
    assert stats.steps == 10
    assert stats.slots_computed == 20
    assert stats.useful_tokens == 12
    assert stats.utilization == pytest.approx(12 / 20)


def test_static_second_batch_waits_for_first():
    # batch size 2 -> two batches: [2, 2] then [8]
    stats = run_static_batch(make_requests([2, 2, 8]), batch_size=2)
    # Batch 1: 2 steps * 2 slots; batch 2: 8 steps * 1 slot
    assert stats.steps == 10
    assert stats.slots_computed == 12
    # Short request in batch 2 finishes only after batch 1 completes.
    assert dict(stats.completions)[2] == 10


def test_continuous_early_finishers_free_slots():
    stats = run_continuous_batch(make_requests([2, 10]), batch_size=2)
    assert stats.steps == 10
    # The short request leaves after step 2; step 3+ compute 1 slot.
    assert stats.slots_computed == 2 * 2 + 8 * 1
    assert stats.utilization == 1.0


def test_continuous_admits_waiting_requests_immediately():
    # A short request frees a slot early; the waiting request joins
    # at step 3 instead of waiting for the whole batch to finish.
    lengths = [2, 10, 4]
    stats = run_continuous_batch(make_requests(lengths), batch_size=2)
    static = run_static_batch(make_requests(lengths), batch_size=2)

    assert dict(stats.completions)[2] == 6
    assert dict(static.completions)[2] == 14
    assert stats.steps == 10
    assert static.steps == 14


def test_continuous_utilization_beats_static_on_mixed_lengths():
    lengths = [3, 20, 5, 14, 2, 18, 7, 11]
    static = run_static_batch(make_requests(lengths), batch_size=4)
    continuous = run_continuous_batch(make_requests(lengths), batch_size=4)

    assert continuous.utilization == 1.0
    assert static.utilization < 1.0
    assert continuous.throughput > static.throughput


def test_single_request_batch_of_one():
    stats = run_continuous_batch(make_requests([5]), batch_size=1)
    assert stats.steps == 5
    assert stats.utilization == 1.0
