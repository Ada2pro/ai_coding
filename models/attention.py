"""Single-head causal self-attention."""

from __future__ import annotations

import math

import numpy as np

from tinygrad.nn_tensor import Linear
from tinygrad.tensor import Tensor


def causal_mask(sequence_length: int) -> Tensor:
    """Return a mask with large negative values above the diagonal."""
    mask = np.triu(np.ones((sequence_length, sequence_length)), k=1)
    return Tensor(mask * -1e9)


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    scale = math.sqrt(q.data.shape[-1])
    scores = (q @ k.T) / scale
    if mask is not None:
        scores = scores + mask
    weights = scores.softmax(axis=-1)
    return weights @ v, weights


class SingleHeadSelfAttention:
    """A single causal self-attention head."""

    def __init__(self, embed_dim: int, head_dim: int, seed: int = 0) -> None:
        self.wq = Linear(embed_dim, head_dim, seed=seed)
        self.wk = Linear(embed_dim, head_dim, seed=seed + 1)
        self.wv = Linear(embed_dim, head_dim, seed=seed + 2)
        self.wo = Linear(head_dim, embed_dim, seed=seed + 3)

    def __call__(self, x: Tensor, use_causal_mask: bool = True) -> Tensor:
        out, _ = self.forward_with_weights(x, use_causal_mask=use_causal_mask)
        return out

    def forward_with_weights(self, x: Tensor, use_causal_mask: bool = True) -> tuple[Tensor, Tensor]:
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        mask = causal_mask(x.data.shape[0]) if use_causal_mask else None
        attended, weights = scaled_dot_product_attention(q, k, v, mask=mask)
        return self.wo(attended), weights

    def parameters(self) -> list[Tensor]:
        return [
            *self.wq.parameters(),
            *self.wk.parameters(),
            *self.wv.parameters(),
            *self.wo.parameters(),
        ]

