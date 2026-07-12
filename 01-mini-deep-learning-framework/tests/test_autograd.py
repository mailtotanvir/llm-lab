from nn import Value


def test_simple_gradient():

    x = Value(2.0)

    y = x * x

    y.backward()

    assert y.data == 4.0
    assert x.grad == 4.0


def test_chain_rule():

    x = Value(3.0)

    y = x * x + x

    y.backward()

    assert x.grad == 7.0


def test_tanh():

    x = Value(0.0)

    y = x.tanh()

    y.backward()

    assert y.data == 0.0
    assert y.grad == 1.0
