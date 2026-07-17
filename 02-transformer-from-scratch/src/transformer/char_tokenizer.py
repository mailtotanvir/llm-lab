class CharacterTokenizer:
    """
    Character-level tokenizer.

    Converts:

    text

    into:

    integer character IDs
    """

    def __init__(self, text):

        characters = sorted(
            set(text)
        )

        self.char_to_id = {
            char: index
            for index, char in enumerate(characters)
        }


        self.id_to_char = {
            index: char
            for char, index in self.char_to_id.items()
        }


    def encode(self, text):

        return [
            self.char_to_id[char]
            for char in text
        ]


    def decode(self, ids):

        return "".join(
            self.id_to_char[index]
            for index in ids
        )


    def vocabulary_size(self):

        return len(
            self.char_to_id
        )
