"""
tokenizer.py
============

Text → numbers.

Language models cannot process strings.

They operate on sequences of token IDs.

Implemented:

- whitespace tokenizer
- character tokenizer
- vocabulary creation
"""

from __future__ import annotations


class WhitespaceTokenizer:

    def __init__(self):

        self.vocab = {}

        self.inverse_vocab = {}


    def fit(
        self,
        text: str,
    ):

        tokens = text.split()

        unique = sorted(
            set(tokens)
        )

        self.vocab = {
            token:i
            for i,token
            in enumerate(unique)
        }

        self.inverse_vocab = {
            i:token
            for token,i
            in self.vocab.items()
        }


    def encode(
        self,
        text: str,
    ):

        return [
            self.vocab[token]
            for token
            in text.split()
        ]


    def decode(
        self,
        ids: list[int],
    ):

        return " ".join(
            self.inverse_vocab[i]
            for i in ids
        )


class CharacterTokenizer:

    def __init__(self):

        self.vocab={}

        self.inverse_vocab={}


    def fit(
        self,
        text:str,
    ):

        chars = sorted(
            set(text)
        )

        self.vocab = {
            c:i
            for i,c
            in enumerate(chars)
        }

        self.inverse_vocab = {
            i:c
            for c,i
            in self.vocab.items()
        }


    def encode(
        self,
        text:str,
    ):

        return [
            self.vocab[c]
            for c in text
        ]


    def decode(
        self,
        ids:list[int],
    ):

        return "".join(
            self.inverse_vocab[i]
            for i in ids
        )