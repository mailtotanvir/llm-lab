from primitives.probability import (
    apply_temperature,
    softmax,
    top_k,
    top_p,
)


def main():

    logits = [
        2.0,
        1.0,
        0.1,
        -1.0,
    ]

    print("Logits")
    print(logits)

    probabilities = softmax(logits)

    print("\nSoftmax")
    print(probabilities)

    print("\nTemperature 0.5")
    print(
        softmax(
            apply_temperature(
                logits,
                0.5,
            )
        )
    )

    print("\nTop-k")
    print(
        top_k(probabilities, 2)
    )

    print("\nTop-p")
    print(
        top_p(probabilities, 0.9)
    )


if __name__ == "__main__":
    main()