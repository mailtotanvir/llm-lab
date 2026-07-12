from nn import Parameter, Value


def test_parameter_wraps_value():

    p = Parameter(Value(3.0))

    assert p.data == 3.0


def test_parameter_gradient():

    x = Value(2.0)

    y = x * x

    p = Parameter(y)

    p.backward()

    assert p.value.grad == 1.0


def test_zero_grad():

    p = Parameter(Value(5.0))

    p.value.grad = 10.0

    p.zero_grad()

    assert p.value.grad == 0.0
