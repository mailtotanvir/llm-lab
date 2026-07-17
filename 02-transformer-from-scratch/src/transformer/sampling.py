import random

from .softmax import softmax


def argmax(values):
    """
    Select highest probability token.
    """

    return max(
        range(len(values)),
        key=lambda index: values[index]
    )



def sample_token(probabilities):
    """
    Random sampling from probability distribution.
    """

    return random.choices(
        range(len(probabilities)),
        weights=probabilities,
        k=1
    )[0]



def generate(
    model,
    tokenizer,
    prompt,
    max_tokens,
    temperature=1.0
):
    """
    Generate text autoregressively.

    Process:

    prompt

    -> model

    -> probabilities

    -> next token

    -> append

    -> repeat
    """

    tokens = tokenizer.encode(
        prompt
    )


    for _ in range(max_tokens):

        logits = model(
            tokens
        )


        next_logits = logits[-1]


        scaled_logits = [
            value / temperature
            for value in next_logits
        ]


        probabilities = softmax(
            scaled_logits
        )


        next_token = sample_token(
            probabilities
        )


        tokens.append(
            next_token
        )


    return tokenizer.decode(
        tokens
    )
