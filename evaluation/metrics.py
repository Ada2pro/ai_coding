"""Small NumPy/Tensor-compatible evaluation metrics."""

from __future__ import annotations

import numpy as np

from tinygrad.tensor import Tensor


ArrayInput = Tensor | np.ndarray


def _as_array(value: ArrayInput) -> np.ndarray:
    if isinstance(value, Tensor):
        return value.data
    return np.asarray(value, dtype=float)


def mse(pred: ArrayInput, target: ArrayInput) -> float:
    pred_array = _as_array(pred)
    target_array = _as_array(target)
    return float(np.mean((pred_array - target_array) ** 2))


def binary_accuracy(pred: ArrayInput, target: ArrayInput, threshold: float = 0.5) -> float:
    pred_array = (_as_array(pred) >= threshold).astype(float)
    target_array = _as_array(target).astype(float)
    return float(np.mean(pred_array == target_array))

