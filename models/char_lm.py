"""Minimal character-level language model."""

from __future__ import annotations

import numpy as np

from data.tokenizer import CharTokenizer
from tinygrad.nn_tensor import Linear
from tinygrad.tensor import Tensor


def one_hot(ids: np.ndarray, vocab_size: int) -> Tensor:
    flat_ids = ids.reshape(-1).astype(int)
    encoded = np.zeros((flat_ids.size, vocab_size), dtype=float)
    encoded[np.arange(flat_ids.size), flat_ids] = 1.0
    return Tensor(encoded)


class Embedding:
    """Embedding lookup implemented as one-hot matrix multiplication."""

    def __init__(self, vocab_size: int, embedding_dim: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.weight = Tensor(rng.normal(0.0, 0.02, size=(vocab_size, embedding_dim)), label="embedding")
        self.vocab_size = vocab_size

    def __call__(self, token_ids: Tensor) -> Tensor:
        return one_hot(token_ids.data, self.vocab_size) @ self.weight

    def parameters(self) -> list[Tensor]:
        return [self.weight]


class CharBigramLanguageModel:
    """Predict each next character from the current character."""

    def __init__(self, vocab_size: int, embedding_dim: int = 16, seed: int = 0) -> None:
        self.embedding = Embedding(vocab_size=vocab_size, embedding_dim=embedding_dim, seed=seed)
        self.classifier = Linear(input_size=embedding_dim, output_size=vocab_size, seed=seed + 1)
        self.vocab_size = vocab_size

    def __call__(self, input_ids: Tensor) -> Tensor:
        embeddings = self.embedding(input_ids)
        return self.classifier(embeddings)

    def parameters(self) -> list[Tensor]:
        return [*self.embedding.parameters(), *self.classifier.parameters()]


def cross_entropy(logits: Tensor, target_ids: Tensor) -> Tensor:
    """Cross entropy over flattened token positions."""
    target_flat = target_ids.data.reshape(-1).astype(int)
    target_one_hot = one_hot(target_flat, logits.data.shape[1])

    exp_logits = logits.exp()
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return -(target_one_hot * probs.log()).sum(axis=1).mean()


def generate(
    model: CharBigramLanguageModel,
    tokenizer: CharTokenizer,
    start: str,
    max_new_chars: int,
    seed: int = 0,
    sample: bool = False,
) -> str:
    if not start:
        raise ValueError("start must not be empty")

    rng = np.random.default_rng(seed)
    generated = start
    current_id = tokenizer.encode(start)[-1]

    for _ in range(max_new_chars):
        logits = model(Tensor([[current_id]])).data[0]
        probs = _softmax(logits)
        if sample:
            next_id = int(rng.choice(np.arange(tokenizer.vocab_size), p=probs))
        else:
            next_id = int(np.argmax(probs))
        generated += tokenizer.decode([next_id])
        current_id = next_id

    return generated


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits)

