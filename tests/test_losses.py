import numpy as np

from tinygrad.nn_tensor import binary_cross_entropy
from tinygrad.tensor import Tensor


def test_binary_cross_entropy_matches_numpy() -> None:
    pred_data = np.array([[0.2], [0.8], [0.6]])
    target_data = np.array([[0.0], [1.0], [1.0]])
    pred = Tensor(pred_data)
    target = Tensor(target_data)

    loss = binary_cross_entropy(pred, target, eps=1e-7)
    loss.backward()

    pred_safe = pred_data * (1.0 - 2e-7) + 1e-7
    expected = -np.mean(
        target_data * np.log(pred_safe) + (1.0 - target_data) * np.log(1.0 - pred_safe)
    )

    np.testing.assert_allclose(loss.data, expected)
    assert pred.grad.shape == pred.data.shape

