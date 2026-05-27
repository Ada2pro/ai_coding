import numpy as np
import pytest

from tinygrad.tensor import Tensor


def test_tensor_elementwise_backward() -> None:
    x = Tensor([0.5, -1.0, 2.0])

    y = (x * x).mean() + x.sum()
    y.backward()

    expected_data = np.mean(x.data * x.data) + np.sum(x.data)
    expected_grad = 2.0 * x.data / x.data.size + 1.0

    np.testing.assert_allclose(y.data, expected_data)
    np.testing.assert_allclose(x.grad, expected_grad)


def test_tensor_broadcast_bias_backward() -> None:
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([[0.5, -0.5, 1.0]])

    y = (x + b).sum()
    y.backward()

    np.testing.assert_allclose(x.grad, np.ones_like(x.data))
    np.testing.assert_allclose(b.grad, np.array([[2.0, 2.0, 2.0]]))


def test_tensor_matmul_tanh_backward_matches_numerical_gradient() -> None:
    x_data = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    w_data = np.array([[0.2, -0.4, 0.1], [0.7, 0.3, -0.2]])
    b_data = np.array([[0.1, -0.2, 0.05]])

    x = Tensor(x_data)
    w = Tensor(w_data)
    b = Tensor(b_data)
    loss = ((x @ w + b).tanh() ** 2).mean()
    loss.backward()

    eps = 1e-6
    row, col = 0, 1

    w_plus = w_data.copy()
    w_minus = w_data.copy()
    w_plus[row, col] += eps
    w_minus[row, col] -= eps
    loss_plus = np.mean(np.tanh(x_data @ w_plus + b_data) ** 2)
    loss_minus = np.mean(np.tanh(x_data @ w_minus + b_data) ** 2)
    numerical_grad = (loss_plus - loss_minus) / (2.0 * eps)

    np.testing.assert_allclose(w.grad[row, col], numerical_grad, rtol=1e-5, atol=1e-7)
    assert b.grad.shape == b.data.shape


def test_tensor_backward_requires_grad_for_non_scalar_output() -> None:
    x = Tensor([1.0, 2.0])

    with pytest.raises(ValueError):
        x.backward()


def test_tensor_log_backward() -> None:
    x = Tensor([0.5, 2.0, 4.0])

    y = x.log().sum()
    y.backward()

    np.testing.assert_allclose(y.data, np.log(x.data).sum())
    np.testing.assert_allclose(x.grad, 1.0 / x.data)


def test_tensor_transpose_backward() -> None:
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    y = (x.T * Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])).sum()
    y.backward()

    np.testing.assert_allclose(y.data, 86.0)
    np.testing.assert_allclose(x.grad, [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])


def test_tensor_softmax_rows_sum_to_one_and_backprops() -> None:
    x = Tensor([[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]])

    probs = x.softmax(axis=1)
    loss = (probs * Tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])).sum()
    loss.backward()

    np.testing.assert_allclose(probs.data.sum(axis=1), [1.0, 1.0])
    assert x.grad.shape == x.data.shape
    assert np.any(np.abs(x.grad) > 0.0)
