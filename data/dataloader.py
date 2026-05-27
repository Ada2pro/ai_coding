"""Small TensorDataset and DataLoader utilities."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from tinygrad.tensor import ArrayLike, Tensor


class TensorDataset:
    """A dataset backed by one or more tensors with matching first dimension."""

    def __init__(self, *tensors: ArrayLike | Tensor) -> None:
        if not tensors:
            raise ValueError("TensorDataset requires at least one tensor")

        self.tensors = [tensor if isinstance(tensor, Tensor) else Tensor(tensor) for tensor in tensors]
        first_size = self.tensors[0].data.shape[0]

        for tensor in self.tensors:
            if tensor.data.shape[0] != first_size:
                raise ValueError("all tensors must have the same first dimension")

    def __len__(self) -> int:
        return self.tensors[0].data.shape[0]

    def __getitem__(self, index: int | np.ndarray | list[int]) -> tuple[Tensor, ...]:
        return tuple(Tensor(tensor.data[index]) for tensor in self.tensors)


class DataLoader:
    """Iterate over a TensorDataset in mini-batches."""

    def __init__(
        self,
        dataset: TensorDataset,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        indices = np.arange(len(self.dataset))

        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(indices)
            self._epoch += 1

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            yield self.dataset[batch_indices]

    def __len__(self) -> int:
        return int(np.ceil(len(self.dataset) / self.batch_size))

