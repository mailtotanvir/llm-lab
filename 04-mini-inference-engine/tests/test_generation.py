import numpy as np
import pytest

from inference.generation import Generator, TinyAttentionLM


@pytest.fixture
def model():
    return TinyAttentionLM(vocab_size=16, model_dim=8, seed=0)


def test_model_logits_shape(model):
    logits = model.next_token_logits_full([1, 2, 3])
    assert logits.shape == (model.vocab_size,)
    assert np.all(np.isfinite(logits))


def test_model_rejects_bad_configuration():
    with pytest.raises(ValueError):
        TinyAttentionLM(vocab_size=1, model_dim=4)
    with pytest.raises(ValueError):
        TinyAttentionLM(vocab_size=4, model_dim=0)


def test_same_seed_same_output(model):
    def make():
        return Generator(model, max_length=32, seed=1)

    first = make().generate([1, 2, 3], num_tokens=5)
    second = make().generate([1, 2, 3], num_tokens=5)
    assert first == second
    assert len(first) == 5


def test_cached_generation_matches_uncached(model):
    def make():
        return Generator(model, max_length=32, temperature=0.9, top_k=5, seed=7)

    cached = make().generate([1, 2, 3], num_tokens=8)
    uncached = make().generate_uncached([1, 2, 3], num_tokens=8)
    assert cached == uncached


def test_greedy_cached_matches_greedy_uncached(model):
    # Greedy removes sampling noise entirely: any mismatch is a bug.
    generator = Generator(model, max_length=32, temperature=0.01, top_k=1, seed=0)

    cached = generator.generate([0, 5, 2], num_tokens=10)
    uncached = generator.generate_uncached([0, 5, 2], num_tokens=10)
    assert cached == uncached


def test_generation_stops_at_max_length():
    model = TinyAttentionLM(vocab_size=8, model_dim=4, seed=2)
    generator = Generator(model, max_length=5)

    generated = generator.generate([1, 2, 3, 4], num_tokens=10)
    # Prompt of 4 + budget of 5 leaves room for a single token.
    assert len(generated) == 1


def test_generated_tokens_in_vocab(model):
    generator = Generator(model, max_length=32, seed=3)
    generated = generator.generate([1], num_tokens=10)
    assert all(0 <= token < model.vocab_size for token in generated)


def test_empty_prompt_rejected(model):
    generator = Generator(model, max_length=16)
    with pytest.raises(ValueError, match="prompt"):
        generator.generate([], num_tokens=3)


def test_different_prompts_diverge(model):
    generator = Generator(model, max_length=32, temperature=1.0, seed=5)
    a = generator.generate([1, 1, 1], num_tokens=8)
    b = generator.generate([2, 3, 4], num_tokens=8)
    assert a != b
