from primitives.tokenizer import (
    CharacterTokenizer,
    WhitespaceTokenizer,
)


def test_word_tokenizer():

    tokenizer = WhitespaceTokenizer()

    tokenizer.fit(
        "hello world hello"
    )


    ids = tokenizer.encode(
        "hello world"
    )


    assert len(ids)==2


    assert tokenizer.decode(ids) == (
        "hello world"
    )


def test_character_tokenizer():

    tokenizer = CharacterTokenizer()

    tokenizer.fit(
        "abc"
    )


    ids = tokenizer.encode(
        "cab"
    )


    assert tokenizer.decode(ids) == "cab"