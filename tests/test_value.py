import math

from tinygrad.value import Value


def test_value_backward_for_composite_expression() -> None:
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")

    out = (a * b + c).tanh()
    out.backward()

    inner = a.data * b.data + c.data
    local_grad = 1.0 - math.tanh(inner) ** 2

    assert math.isclose(out.data, math.tanh(inner))
    assert math.isclose(a.grad, b.data * local_grad)
    assert math.isclose(b.grad, a.data * local_grad)
    assert math.isclose(c.grad, local_grad)


def test_value_handles_reused_nodes() -> None:
    x = Value(3.0)

    y = x * x + x
    y.backward()

    assert math.isclose(y.data, 12.0)
    assert math.isclose(x.grad, 7.0)


def test_value_single_neuron_expression() -> None:
    x1 = Value(2.0, label="x1")
    x2 = Value(0.0, label="x2")
    w1 = Value(-3.0, label="w1")
    w2 = Value(1.0, label="w2")
    b = Value(6.8813735870195432, label="b")

    n = x1 * w1 + x2 * w2 + b
    out = n.tanh()
    out.backward()

    assert round(out.data, 6) == 0.707107
    assert round(w1.grad, 6) == 1.0
    assert round(w2.grad, 6) == 0.0
    assert round(b.grad, 6) == 0.5


def test_value_sigmoid_backward() -> None:
    x = Value(0.25)

    y = x.sigmoid()
    y.backward()

    expected = 1.0 / (1.0 + math.exp(-0.25))
    assert math.isclose(y.data, expected)
    assert math.isclose(x.grad, expected * (1.0 - expected))


def test_value_backward_matches_numerical_gradient() -> None:
    def expression(a_data: float, b_data: float, c_data: float) -> Value:
        a = Value(a_data)
        b = Value(b_data)
        c = Value(c_data)
        return ((a * b + c).tanh() + a**2) / 3.0

    a = Value(0.7)
    b = Value(-1.3)
    c = Value(0.2)
    out = ((a * b + c).tanh() + a**2) / 3.0
    out.backward()

    eps = 1e-6
    for value, arg_index in [(a, 0), (b, 1), (c, 2)]:
        args = [a.data, b.data, c.data]

        args[arg_index] += eps
        loss_plus = expression(*args).data

        args[arg_index] -= 2.0 * eps
        loss_minus = expression(*args).data

        numerical_grad = (loss_plus - loss_minus) / (2.0 * eps)
        assert math.isclose(value.grad, numerical_grad, rel_tol=1e-5, abs_tol=1e-7)
