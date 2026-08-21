"""
Sampling Decoders
=================

Strategies that turn a vector of logits into the next token.

Mathematics
-----------
The softmax distribution with temperature T:

    p_i = exp(logit_i / T) / sum_j exp(logit_j / T)

* T -> 0    : distribution collapses to the argmax (greedy)
* T = 1     : the model's raw distribution
* T -> inf  : distribution flattens toward uniform

Truncated sampling restricts the support before renormalizing:

* top-k    : keep the k highest-probability tokens
* top-p    : keep the smallest set whose cumulative
             probability reaches p (nucleus sampling)
"""

from __future__ import annotations

import math

import numpy as np


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Temperature-scaled softmax.

    Parameters
    ----------
    logits : (vocab_size,)
    temperature : float, must be > 0

    Returns
    -------
    (vocab_size,) probabilities summing to 1.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    scaled = logits / temperature
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def greedy_decode(logits: np.ndarray) -> int:
    """
    Deterministic decoding: always pick the argmax token.

    Cheap and reproducible, but repetitive for open-ended text.
    """
    return int(np.argmax(logits))


def sample_with_temperature(
    logits: np.ndarray,
    temperature: float = 1.0,
    generator: np.random.Generator | None = None,
) -> int:
    """
    Sample from the temperature-scaled distribution.
    """
    probabilities = softmax_with_temperature(logits, temperature)
    generator = generator or np.random.default_rng()
    return int(generator.choice(len(probabilities), p=probabilities))


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """
    Return logits where all but the k largest are set to -inf.

    Parameters
    ----------
    logits : (vocab_size,)
    k : int, number of tokens to keep (>= 1)

    Returns
    -------
    (vocab_size,) filtered logits.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    k = min(k, len(logits))

    filtered = np.full_like(logits, -np.inf, dtype=np.float64)
    keep = np.argsort(logits)[-k:]
    filtered[keep] = logits[keep]
    return filtered


def top_p_filter(logits: np.ndarray, p: float) -> np.ndarray:
    """
    Nucleus filtering: keep the smallest set of tokens whose
    cumulative probability reaches p.

    Parameters
    ----------
    logits : (vocab_size,)
    p : float in (0, 1]

    Returns
    -------
    (vocab_size,) filtered logits.
    """
    if not 0.0 < p <= 1.0:
        raise ValueError("p must be in (0, 1]")

    probabilities = softmax_with_temperature(logits)
    order = np.argsort(probabilities)[::-1]  # descending
    cumulative = np.cumsum(probabilities[order])

    # Tokens past the nucleus boundary are removed. The boundary is
    # the first index where the running sum reaches or exceeds p.
    cutoff = int(np.searchsorted(cumulative, p) + 1)
    keep = np.sort(order[:cutoff])

    filtered = np.full_like(logits, -np.inf, dtype=np.float64)
    filtered[keep] = logits[keep]
    return filtered


def sample(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: np.random.Generator | None = None,
) -> int:
    """
    Full decoding pipeline used by the generation loop:

        logits -> top-k filter -> top-p filter -> temperature softmax -> sample

    Parameters
    ----------
    logits : (vocab_size,)
    temperature : temperature scaling (applied after truncation).
    top_k : optional top-k truncation.
    top_p : optional nucleus truncation.
    generator : optional numpy generator for reproducibility.

    Returns
    -------
    int : sampled token id.
    """
    filtered = np.asarray(logits, dtype=np.float64)

    if top_k is not None:
        filtered = top_k_filter(filtered, top_k)
    if top_p is not None:
        filtered = top_p_filter(filtered, top_p)

    return sample_with_temperature(filtered, temperature, generator)


if __name__ == "__main__":
    logits = np.array([1.0, 2.0, 3.0, 0.1, 0.05])

    print("greedy:", greedy_decode(logits))
    print("T=0.1 :", softmax_with_temperature(logits, 0.1).round(3))
    print("T=2.0 :", softmax_with_temperature(logits, 2.0).round(3))
    print("top-2 :", top_k_filter(logits, 2))
    print("top-p=0.8:", top_p_filter(logits, 0.8))
