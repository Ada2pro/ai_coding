"""A small character-level RNN language model."""

from __future__ import annotations

import numpy as np

from data.tokenizer import CharTokenizer
from models.char_lm import Embedding, cross_entropy, _softmax
from tinygrad.tensor import Tensor


class CharRNNLanguageModel:
    """Elman RNN for next-character prediction."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 16,
        hidden_size: int = 32,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.embedding = Embedding(vocab_size=vocab_size, embedding_dim=embedding_dim, seed=seed)
        self.wxh = Tensor(rng.normal(0.0, 0.2, size=(embedding_dim, hidden_size)), label="wxh")
        self.whh = Tensor(rng.normal(0.0, 0.2, size=(hidden_size, hidden_size)), label="whh")
        self.bh = Tensor(np.zeros((1, hidden_size)), label="bh")
        self.why = Tensor(rng.normal(0.0, 0.2, size=(hidden_size, vocab_size)), label="why")
        self.by = Tensor(np.zeros((1, vocab_size)), label="by")
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

    def initial_hidden(self, batch_size: int) -> Tensor:
        return Tensor(np.zeros((batch_size, self.hidden_size)))

    def step(self, token_ids: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        embedding = self.embedding(token_ids)
        next_hidden = (embedding @ self.wxh + hidden @ self.whh + self.bh).tanh()
        logits = next_hidden @ self.why + self.by
        return logits, next_hidden

    def __call__(self, input_ids: Tensor) -> list[Tensor]:
        batch_size, sequence_length = input_ids.data.shape
        hidden = self.initial_hidden(batch_size)
        logits_by_step: list[Tensor] = []

        for t in range(sequence_length):
            token_t = Tensor(input_ids.data[:, t : t + 1])
            logits, hidden = self.step(token_t, hidden)
            logits_by_step.append(logits)

        return logits_by_step

    def parameters(self) -> list[Tensor]:
        return [
            *self.embedding.parameters(),
            self.wxh,
            self.whh,
            self.bh,
            self.why,
            self.by,
        ]


def sequence_cross_entropy(logits_by_step: list[Tensor], target_ids: Tensor) -> Tensor:
    losses = []
    for t, logits in enumerate(logits_by_step):
        target_t = Tensor(target_ids.data[:, t : t + 1])
        losses.append(cross_entropy(logits, target_t))
    return sum(losses, Tensor(0.0)) / len(losses)


def generate(
    model: CharRNNLanguageModel,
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
    hidden = model.initial_hidden(batch_size=1)
    logits = None

    for token_id in tokenizer.encode(start):
        logits, hidden = model.step(Tensor([[token_id]]), hidden)

    for _ in range(max_new_chars):
        assert logits is not None
        probs = _softmax(logits.data[0])
        if sample:
            next_id = int(rng.choice(np.arange(tokenizer.vocab_size), p=probs))
        else:
            next_id = int(np.argmax(probs))
        generated += tokenizer.decode([next_id])
        logits, hidden = model.step(Tensor([[next_id]]), hidden)

    return generated

