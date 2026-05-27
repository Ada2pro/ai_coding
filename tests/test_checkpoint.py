import numpy as np
import pytest

from tinygrad.nn_tensor import Linear
from training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_roundtrip(tmp_path) -> None:
    model = Linear(input_size=2, output_size=3, seed=0)
    path = tmp_path / "model.npz"
    original = [param.data.copy() for param in model.parameters()]

    save_checkpoint(model.parameters(), path)

    for param in model.parameters():
        param.data += 10.0

    load_checkpoint(model.parameters(), path)

    for param, expected in zip(model.parameters(), original, strict=True):
        np.testing.assert_allclose(param.data, expected)


def test_checkpoint_rejects_shape_mismatch(tmp_path) -> None:
    source = Linear(input_size=2, output_size=3, seed=0)
    target = Linear(input_size=2, output_size=2, seed=0)
    path = tmp_path / "model.npz"

    save_checkpoint(source.parameters(), path)

    with pytest.raises(ValueError):
        load_checkpoint(target.parameters(), path)

