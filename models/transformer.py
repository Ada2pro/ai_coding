"""Minimal Transformer block components."""

from __future__ import annotations

import numpy as np

from models.attention import SingleHeadSelfAttention
from models.char_lm import Embedding
from tinygrad.nn_tensor import Linear
from tinygrad.tensor import Tensor


class PositionEmbedding:
    """Learned position embeddings for sequence positions."""

    def __init__(self, max_length: int, embed_dim: int, seed: int = 0) -> None:
        self.embedding = Embedding(vocab_size=max_length, embedding_dim=embed_dim, seed=seed)
        self.max_length = max_length
        self.embed_dim = embed_dim

    def __call__(self, sequence_length: int) -> Tensor:
        if sequence_length > self.max_length:
            raise ValueError("sequence_length exceeds max_length")
        positions = Tensor(np.arange(sequence_length).reshape(-1, 1))
        return self.embedding(positions)

    def parameters(self) -> list[Tensor]:
        return self.embedding.parameters()


class LayerNorm:
    """Layer normalization over the last dimension."""

    def __init__(self, embed_dim: int, eps: float = 1e-5) -> None:
        self.gamma = Tensor(np.ones((1, embed_dim)), label="layernorm_gamma")
        self.beta = Tensor(np.zeros((1, embed_dim)), label="layernorm_beta")
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        mean = x.mean(axis=1, keepdims=True)
        variance = ((x - mean) ** 2).mean(axis=1, keepdims=True)
        normalized = (x - mean) / ((variance + self.eps) ** 0.5)
        return normalized * self.gamma + self.beta

    def parameters(self) -> list[Tensor]:
        return [self.gamma, self.beta]


class FeedForward:
    """Transformer feed-forward network."""

    def __init__(self, embed_dim: int, hidden_dim: int, seed: int = 0) -> None:
        self.fc1 = Linear(embed_dim, hidden_dim, seed=seed)
        self.fc2 = Linear(hidden_dim, embed_dim, seed=seed + 1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.fc2(self.fc1(x).relu())

    def parameters(self) -> list[Tensor]:
        return [*self.fc1.parameters(), *self.fc2.parameters()]


class TransformerBlock:
    """Single-head causal Transformer block."""

    def __init__(self, embed_dim: int, head_dim: int, ff_hidden_dim: int, seed: int = 0) -> None:
        self.attention = SingleHeadSelfAttention(embed_dim=embed_dim, head_dim=head_dim, seed=seed)
        self.ln1 = LayerNorm(embed_dim)
        self.feed_forward = FeedForward(embed_dim=embed_dim, hidden_dim=ff_hidden_dim, seed=seed + 10)
        self.ln2 = LayerNorm(embed_dim)

    def __call__(self, x: Tensor) -> Tensor:
        attended = self.attention(x, use_causal_mask=True)
        x = self.ln1(x + attended)
        fed = self.feed_forward(x)
        return self.ln2(x + fed)

    def parameters(self) -> list[Tensor]:
        return [
            *self.attention.parameters(),
            *self.ln1.parameters(),
            *self.feed_forward.parameters(),
            *self.ln2.parameters(),
        ]

