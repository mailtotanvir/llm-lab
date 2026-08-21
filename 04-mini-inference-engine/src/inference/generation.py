"""
Generation Loop
===============

Ties the KV cache and the sampling decoders into a complete
autoregressive generation loop, and provides a tiny self-contained
language model to run it on.

Anatomy of a production generation loop:

    1. PREFILL: process the whole prompt once, filling the cache.
    2. DECODE:  one token at a time, each step attending to the
                cache and appending its own key/value.
    3. STOP:    emit an end-of-sequence token or hit max_length.

The toy model here is a single-head causal attention language
model. It is deliberately minimal: the point is the loop, not
the model.
"""

from __future__ import annotations

import numpy as np

from inference.cached_attention import (
    cached_attention_step,
    full_causal_attention,
)
from inference.kv_cache import KVCache
from inference import sampling


class TinyAttentionLM:
    """
    Minimal decoder-only language model:

        token embedding -> one causal attention head -> linear head

    Parameters
    ----------
    vocab_size : int
    model_dim : int (must equal head_dim; single head)
    seed : RNG seed for reproducible random weights.
    """

    def __init__(self, vocab_size: int, model_dim: int, seed: int = 0):
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if model_dim < 1:
            raise ValueError("model_dim must be >= 1")

        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(model_dim)

        self.vocab_size = vocab_size
        self.model_dim = model_dim

        self.embedding = rng.standard_normal((vocab_size, model_dim)) * scale
        self.w_q = rng.standard_normal((model_dim, model_dim)) * scale
        self.w_k = rng.standard_normal((model_dim, model_dim)) * scale
        self.w_v = rng.standard_normal((model_dim, model_dim)) * scale
        self.head = rng.standard_normal((model_dim, vocab_size)) * scale

    def project(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Embed tokens and project to queries, keys, values.

        Each return value has shape (num_tokens, 1, model_dim).
        """
        x = self.embedding[tokens]
        # Insert a head axis: (num_tokens, 1, model_dim)
        return (
            (x @ self.w_q)[:, np.newaxis, :],
            (x @ self.w_k)[:, np.newaxis, :],
            (x @ self.w_v)[:, np.newaxis, :],
        )

    def next_token_logits_full(self, tokens: list[int]) -> np.ndarray:
        """
        Logits for the next token computed with full attention
        over the entire sequence (no cache). Used to verify the
        cached path.
        """
        token_array = np.asarray(tokens, dtype=int)
        q, k, v = self.project(token_array)
        attended = full_causal_attention(q, k, v)  # (t, 1, d)
        last = attended[-1, 0]
        return last @ self.head


class Generator:
    """
    Autoregressive generation loop with KV caching.

    Parameters
    ----------
    model : TinyAttentionLM
    max_length : total sequence budget (prompt + generated).
    temperature, top_k, top_p : decoding options passed to
        inference.sampling.sample.
    seed : RNG seed for reproducible sampling.
    """

    def __init__(
        self,
        model: TinyAttentionLM,
        max_length: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int = 0,
    ):
        self.model = model
        self.max_length = max_length
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.generator = np.random.default_rng(seed)

    def generate(self, prompt: list[int], num_tokens: int) -> list[int]:
        """
        Generate ``num_tokens`` tokens after ``prompt``.

        Returns
        -------
        list[int] : the generated token ids (prompt not included).
        """
        if not prompt:
            raise ValueError("prompt must contain at least one token")

        model = self.model
        cache = KVCache(self.max_length, num_heads=1, head_dim=model.model_dim)

        # --- PREFILL: process the entire prompt in one pass ---
        token_array = np.asarray(prompt, dtype=int)
        q, k, v = model.project(token_array)
        cache.append(k, v)

        # Logits for the token after the prompt come from the
        # last prompt position's query against the full cache.
        attended = cached_attention_step(q[-1], cache)
        last_logits = attended[0] @ model.head

        generated: list[int] = []
        while len(generated) < num_tokens:
            if cache.is_full:
                break

            next_token = sampling.sample(
                last_logits,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                generator=self.generator,
            )
            generated.append(next_token)

            if len(generated) == num_tokens or cache.is_full:
                break

            # --- DECODE: single-token step ---
            token_array = np.asarray([next_token], dtype=int)
            q_new, k_new, v_new = model.project(token_array)
            cache.append(k_new, v_new)
            attended = cached_attention_step(q_new[0], cache)
            last_logits = attended[0] @ model.head

        return generated

    def generate_uncached(self, prompt: list[int], num_tokens: int) -> list[int]:
        """
        Identical decoding without the KV cache: every step
        recomputes full attention over the whole sequence.

        Used to demonstrate that the cached loop is exact and to
        show the cost the cache removes.
        """
        if not prompt:
            raise ValueError("prompt must contain at least one token")

        tokens = list(prompt)
        generated: list[int] = []

        for _ in range(num_tokens):
            logits = self.model.next_token_logits_full(tokens)
            next_token = sampling.sample(
                logits,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                generator=self.generator,
            )
            generated.append(next_token)
            tokens.append(next_token)

        return generated


if __name__ == "__main__":
    model = TinyAttentionLM(vocab_size=32, model_dim=16, seed=42)

    def make_generator():
        return Generator(
            model,
            max_length=64,
            temperature=0.8,
            top_k=5,
            seed=7,
        )

    prompt = [1, 2, 3]

    cached = make_generator().generate(prompt, num_tokens=10)
    uncached = make_generator().generate_uncached(prompt, num_tokens=10)

    print("cached   :", cached)
    print("uncached :", uncached)
    print("identical:", cached == uncached)
