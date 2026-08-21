"""
End-to-end example: generate tokens with the mini inference engine.

Compares decoding strategies on the same toy model and demonstrates
that cached generation matches full-attention generation.

Run from 04-mini-inference-engine:

    PYTHONPATH=src python examples/generate_text.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from inference.generation import Generator, TinyAttentionLM
from inference.sampling import softmax_with_temperature


def main():
    model = TinyAttentionLM(vocab_size=32, model_dim=16, seed=42)
    prompt = [1, 2, 3]

    print("Mini Inference Engine")
    print("=====================")
    print(f"prompt tokens : {prompt}\n")

    # -- Decoding strategies -------------------------------------------
    strategies = [
        ("greedy  (top_k=1)", dict(top_k=1)),
        ("top_k=3, T=0.8   ", dict(top_k=3, temperature=0.8)),
        ("top_p=0.9, T=1.2 ", dict(top_p=0.9, temperature=1.2)),
    ]

    for name, options in strategies:
        generator = Generator(model, max_length=64, seed=7, **options)
        generated = generator.generate(prompt, num_tokens=12)
        print(f"{name}: {generated}")

    # -- Cache correctness ---------------------------------------------
    print("\nCache verification")
    print("------------------")

    def make():
        return Generator(model, max_length=64, temperature=0.8,
                         top_k=5, seed=7)

    cached = make().generate(prompt, num_tokens=12)
    uncached = make().generate_uncached(prompt, num_tokens=12)
    print(f"cached   == uncached : {cached == uncached}")

    # -- Temperature effect --------------------------------------------
    print("\nTemperature effect on the next-token distribution")
    print("--------------------------------------------------")

    logits = model.next_token_logits_full(prompt)
    for temperature in (0.1, 1.0, 5.0):
        probabilities = softmax_with_temperature(logits, temperature)
        print(f"T={temperature:>4}: top token {int(np.argmax(probabilities))}, "
              f"prob {probabilities.max():.3f}, spread {probabilities.max() - probabilities.min():.3f}")


if __name__ == "__main__":
    main()
