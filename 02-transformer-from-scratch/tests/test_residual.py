from transformer.residual import ResidualConnection


class AddOneLayer:

    def __call__(self, inputs):

        return [
            [
                value + 1
                for value in row
            ]
            for row in inputs
        ]



def test_residual_adds_original_input():

    residual = ResidualConnection(
        AddOneLayer()
    )


    inputs = [
        [
            1.0,
            2.0,
        ],
        [
            3.0,
            4.0,
        ],
    ]


    output = residual(inputs)


    assert output == [
        [
            3.0,
            5.0,
        ],
        [
            7.0,
            9.0,
        ],
    ]



def test_residual_preserves_shape():

    residual = ResidualConnection(
        AddOneLayer()
    )


    inputs = [
        [
            1.0,
            2.0,
            3.0,
        ]
    ]


    output = residual(inputs)


    assert len(output) == 1

    assert len(output[0]) == 3
