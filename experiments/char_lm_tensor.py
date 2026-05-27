"""Train a minimal character-level language model."""

from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataloader import DataLoader
from data.lm_dataset import LanguageModelingDataset
from data.tokenizer import CharTokenizer
from models.char_lm import CharBigramLanguageModel, cross_entropy, generate
from training.optim import TensorAdam
from training.trainer import Trainer


DEFAULT_TEXT = "hello tiny language model\n" * 32


def train_char_lm(
    text: str = DEFAULT_TEXT,
    context_length: int = 8,
    embedding_dim: int = 16,
    epochs: int = 300,
    lr: float = 0.05,
    batch_size: int = 16,
    log_every: int = 50,
) -> tuple[CharBigramLanguageModel, CharTokenizer, list[float]]:
    tokenizer = CharTokenizer.from_text(text)
    dataset = LanguageModelingDataset.from_text(text, tokenizer, context_length=context_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, seed=0)

    model = CharBigramLanguageModel(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=embedding_dim,
        seed=0,
    )
    optimizer = TensorAdam(model.parameters(), lr=lr)
    trainer = Trainer(model=model, optimizer=optimizer, loss_fn=cross_entropy)
    history = trainer.fit(dataloader, epochs=epochs, log_every=log_every)
    return model, tokenizer, history.losses


if __name__ == "__main__":
    trained_model, tokenizer, losses = train_char_lm()
    sample = generate(trained_model, tokenizer, start="h", max_new_chars=80)

    print("\ninitial/final loss:")
    print(f"{losses[0]:.6f} -> {losses[-1]:.6f}")
    print("\ngenerated:")
    print(sample)
