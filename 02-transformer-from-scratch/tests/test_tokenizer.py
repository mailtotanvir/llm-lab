from transformer.tokenizer import Tokenizer


def test_tokenization():

    tokenizer = Tokenizer()

    tokens = tokenizer.tokenize(
        "hello world"
    )

    assert tokens == [
        "hello",
        "world"
    ]


def test_vocabulary_creation():

    tokenizer = Tokenizer()

    vocab = tokenizer.build_vocabulary(
        "hello world hello"
    )

    assert len(vocab) == 2


def test_encode_decode():

    tokenizer = Tokenizer()

    text = "hello world"

    vocab = tokenizer.build_vocabulary(text)

    ids = tokenizer.encode(
        text,
        vocab
    )

    assert len(ids) == 2

    decoded = tokenizer.decode(
        ids,
        vocab
    )

    assert decoded == text
