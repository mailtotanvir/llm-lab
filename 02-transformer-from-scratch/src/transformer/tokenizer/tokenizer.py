import re


class Tokenizer:
    """
    Simple whitespace tokenizer.

    Example:

    "hello world"

    becomes:

    ["hello", "world"]
    """

    def tokenize(self, text):
        return re.findall(r"\w+|[^\w\s]", text)


    def build_vocabulary(self, text):
        from .vocabulary import Vocabulary

        tokens = self.tokenize(text)

        return Vocabulary(tokens)


    def encode(self, text, vocabulary):
        tokens = self.tokenize(text)

        return [
            vocabulary.encode_token(token)
            for token in tokens
        ]


    def decode(self, ids, vocabulary):
        tokens = [
            vocabulary.decode_id(idx)
            for idx in ids
        ]

        return " ".join(tokens)
