from transformer.char_tokenizer import CharacterTokenizer
from transformer.char_dataset import CharacterDataset



def test_character_tokenizer():

    text = "hello"


    tokenizer = CharacterTokenizer(
        text
    )


    ids = tokenizer.encode(
        text
    )


    decoded = tokenizer.decode(
        ids
    )


    assert decoded == text



def test_character_dataset():

    ids = [
        0,
        1,
        2,
        3,
        4,
    ]


    dataset = CharacterDataset(
        ids,
        sequence_length=3
    )


    inputs, targets = dataset[0]


    assert inputs == [
        0,
        1,
        2,
    ]


    assert targets == [
        1,
        2,
        3,
    ]
