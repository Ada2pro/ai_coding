"""Train a character RNN and compare it with the bigram model."""

from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataloader import DataLoader
from data.lm_dataset import LanguageModelingDataset
from data.tokenizer import CharTokenizer
from experiments.char_lm_tensor import train_char_lm
from models.char_lm import generate as generate_bigram
from models.char_rnn import CharRNNLanguageModel, generate as generate_rnn, sequence_cross_entropy
from training.optim import TensorAdam


DEFAULT_TEXT = "aab" * 96


def train_char_rnn(
    text: str = DEFAULT_TEXT,
    context_length: int = 6,
    embedding_dim: int = 8,
    hidden_size: int = 16,
    epochs: int = 120,
    lr: float = 0.03,
    batch_size: int = 24,
    log_every: int = 20,
) -> tuple[CharRNNLanguageModel, CharTokenizer, list[float]]:
    tokenizer = CharTokenizer.from_text(text)
    dataset = LanguageModelingDataset.from_text(text, tokenizer, context_length=context_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, seed=0)

    model = CharRNNLanguageModel(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        seed=0,
    )
    optimizer = TensorAdam(model.parameters(), lr=lr)
    losses: list[float] = []

    for epoch in range(1, epochs + 1):
        batch_losses: list[float] = []

        for x, y in dataloader:
            logits_by_step = model(x)
            loss = sequence_cross_entropy(logits_by_step, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_losses.append(float(loss.data))

        epoch_loss = sum(batch_losses) / len(batch_losses)
        losses.append(epoch_loss)

        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"epoch={epoch:5d} loss={epoch_loss:.6f}")

    return model, tokenizer, losses


def compare_bigram_and_rnn(text: str = DEFAULT_TEXT) -> tuple[str, str, list[float]]:
    bigram_model, bigram_tokenizer, _ = train_char_lm(
        text=text,
        context_length=6,
        embedding_dim=8,
        epochs=100,
        lr=0.05,
        batch_size=24,
        log_every=0,
    )
    rnn_model, rnn_tokenizer, rnn_losses = train_char_rnn(text=text, log_every=0)

    bigram_sample = generate_bigram(bigram_model, bigram_tokenizer, start="a", max_new_chars=17)
    rnn_sample = generate_rnn(rnn_model, rnn_tokenizer, start="a", max_new_chars=17)
    return bigram_sample, rnn_sample, rnn_losses


if __name__ == "__main__":
    trained_model, tokenizer, losses = train_char_rnn()
    rnn_sample = generate_rnn(trained_model, tokenizer, start="a", max_new_chars=30)
    bigram_sample, comparison_rnn_sample, _ = compare_bigram_and_rnn()

    print("\ninitial/final RNN loss:")
    print(f"{losses[0]:.6f} -> {losses[-1]:.6f}")
    print("\nRNN generated:")
    print(rnn_sample)
    print("\nBigram generated from same pattern:")
    print(bigram_sample)
    print("\nRNN generated from same pattern:")
    print(comparison_rnn_sample)
