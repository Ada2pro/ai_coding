import numpy as np

from evaluation.metrics import binary_accuracy, mse
from tinygrad.tensor import Tensor


def test_mse_accepts_tensor_and_numpy() -> None:
    pred = Tensor([[1.0], [2.0], [4.0]])
    target = np.array([[1.0], [3.0], [2.0]])

    assert mse(pred, target) == (0.0 + 1.0 + 4.0) / 3.0


def test_binary_accuracy_thresholds_predictions() -> None:
    pred = Tensor([[0.2], [0.7], [0.51], [0.49]])
    target = Tensor([[0.0], [1.0], [1.0], [1.0]])

    assert binary_accuracy(pred, target) == 0.75

