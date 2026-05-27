import numpy as np

from tinygrad.tensor import Tensor
from training.optim import TensorAdam


def test_tensor_adam_updates_parameter() -> None:
    param = Tensor([[1.0, -2.0]])
    param.grad = np.array([[0.5, -0.25]])
    optimizer = TensorAdam([param], lr=0.01)

    before = param.data.copy()
    optimizer.step()

    assert optimizer.t == 1
    assert not np.allclose(param.data, before)

