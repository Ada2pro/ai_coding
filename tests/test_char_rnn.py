import numpy as np

from data.tokenizer import CharTokenizer
from experiments.char_rnn_tensor import train_char_rnn
from models.char_rnn import CharRNNLanguageModel, generate, sequence_cross_entropy
from tinygrad.tensor import Tensor


def test_char_rnn_forward_shapes() -> None:
    tokenizer = CharTokenizer.from_text("abc")
    model = CharRNNLanguageModel(vocab_size=tokenizer.vocab_size, embedding_dim=4, hidden_size=5, seed=0)
    logits_by_step = model(Tensor([[0.0, 1.0, 2.0], [1.0, 2.0, 0.0]]))

    assert len(logits_by_step) == 3
    for logits in logits_by_step:
        assert logits.data.shape == (2, 3)


def test_sequence_cross_entropy_returns_scalar_and_backprops() -> None:
    tokenizer = CharTokenizer.from_text("ab")
    model = CharRNNLanguageModel(vocab_size=tokenizer.vocab_size, embedding_dim=4, hidden_size=5, seed=0)
    x = Tensor([[0.0, 1.0, 0.0]])
    y = Tensor([[1.0, 0.0, 1.0]])

    loss = sequence_cross_entropy(model(x), y)
    loss.backward()

    assert loss.data.shape == ()
    assert any(np.any(param.grad != 0.0) for param in model.parameters())


def test_char_rnn_trains_context_dependent_pattern() -> None:
    model, tokenizer, losses = train_char_rnn(
        text="aab" * 64,
        context_length=6,
        embedding_dim=8,
        hidden_size=16,
        epochs=40,
        lr=0.03,
        batch_size=24,
        log_every=0,
    )

    assert losses[-1] < losses[0]
    assert losses[-1] < 0.1
    assert generate(model, tokenizer, start="a", max_new_chars=17) == "abaabaabaabaabaaba"

