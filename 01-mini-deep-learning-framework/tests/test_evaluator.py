import numpy as np

from nn import Evaluator, Linear


def test_predict():

    model = Linear(
        2,
        1,
    )

    evaluator = Evaluator(model)

    x = np.ones((4, 2))

    output = evaluator.predict(x)

    assert output.shape == (
        4,
        1,
    )


def test_evaluate_accuracy():

    model = Linear(
        2,
        1,
    )

    evaluator = Evaluator(model)

    x = np.ones((4, 2))

    y = np.ones((4, 1))

    score = evaluator.evaluate(
        x,
        y,
    )

    assert isinstance(
        score,
        float,
    )
