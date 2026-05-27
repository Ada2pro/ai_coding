"""Character-level tokenizer."""

from __future__ import annotations


class CharTokenizer:
    """A tiny character tokenizer built from observed text."""

    def __init__(self) -> None:
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def fit(self, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        return self

    def encode(self, text: str) -> list[int]:
        if not self.stoi:
            raise ValueError("tokenizer must be fit before encode")

        ids: list[int] = []
        for ch in text:
            if ch not in self.stoi:
                raise ValueError(f"unknown character: {ch!r}")
            ids.append(self.stoi[ch])
        return ids

    def decode(self, ids: list[int]) -> str:
        if not self.itos:
            raise ValueError("tokenizer must be fit before decode")

        chars: list[str] = []
        for token_id in ids:
            if token_id not in self.itos:
                raise ValueError(f"unknown token id: {token_id}")
            chars.append(self.itos[token_id])
        return "".join(chars)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls().fit(text)

