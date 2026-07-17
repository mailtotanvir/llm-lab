class Vocabulary:
    """
    Maps tokens <-> integer ids.

    Example:

    "hello world"

    becomes:

    [1, 2]
    """

    def __init__(self, tokens):
        unique_tokens = sorted(set(tokens))

        self.token_to_id = {
            token: idx
            for idx, token in enumerate(unique_tokens)
        }

        self.id_to_token = {
            idx: token
            for token, idx in self.token_to_id.items()
        }


    def __len__(self):
        return len(self.token_to_id)


    def encode_token(self, token):
        return self.token_to_id[token]


    def decode_id(self, idx):
        return self.id_to_token[idx]
