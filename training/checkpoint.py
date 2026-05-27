"""Checkpoint helpers for Tensor parameters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tinygrad.tensor import Tensor


def save_checkpoint(params: list[Tensor], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"param_{i}": param.data for i, param in enumerate(params)}
    np.savez(path, **arrays)


def load_checkpoint(params: list[Tensor], path: str | Path) -> None:
    with np.load(Path(path)) as arrays:
        if len(arrays.files) != len(params):
            raise ValueError("checkpoint parameter count does not match model")

        for i, param in enumerate(params):
            key = f"param_{i}"
            if key not in arrays:
                raise ValueError(f"missing parameter in checkpoint: {key}")

            saved = arrays[key]
            if saved.shape != param.data.shape:
                raise ValueError(
                    f"shape mismatch for {key}: checkpoint {saved.shape}, model {param.data.shape}"
                )
            param.data[...] = saved

