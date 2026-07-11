from primitives.autodiff import Value


def test_add_gradient():

    a = Value(2)

    b = Value(3)

    c = a+b

    c.backward()

    assert a.grad == 1

    assert b.grad == 1


def test_multiply_gradient():

    a = Value(2)

    b = Value(3)

    c = a*b

    c.backward()

    assert a.grad == 3

    assert b.grad == 2


def test_chain_rule():

    a = Value(2)

    b = Value(3)

    c = a*b

    d = c+a

    d.backward()

    assert a.grad == 4

    assert b.grad == 2