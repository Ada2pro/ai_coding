"""Next-token prediction dataset utilities."""

from __future__ import annotations

import numpy as np

from data.tokenizer import CharTokenizer
from tinygrad.tensor import Tensor


class LanguageModelingDataset:
    """Create fixed-length input/label pairs for next-token prediction."""

    def __init__(self, token_ids: list[int], context_length: int) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if len(token_ids) <= context_length:
            raise ValueError("token_ids must be longer than context_length")

        self.token_ids = np.array(token_ids, dtype=float)
        self.context_length = context_length

    @classmethod
    def from_text(
        cls,
        text: str,
        tokenizer: CharTokenizer,
        context_length: int,
    ) -> "LanguageModelingDataset":
        return cls(tokenizer.encode(text), context_length=context_length)

    def __len__(self) -> int:
        return len(self.token_ids) - self.context_length

    def __getitem__(self, index: int | np.ndarray | list[int]) -> tuple[Tensor, Tensor]:
        if isinstance(index, int):
            input_ids = self.token_ids[index : index + self.context_length]
            labels = self.token_ids[index + 1 : index + self.context_length + 1]
            return Tensor(input_ids), Tensor(labels)

        indices = np.asarray(index)
        input_batch = np.stack([
            self.token_ids[i : i + self.context_length]
            for i in indices
        ])
        label_batch = np.stack([
            self.token_ids[i + 1 : i + self.context_length + 1]
            for i in indices
        ])
        return Tensor(input_batch), Tensor(label_batch)

