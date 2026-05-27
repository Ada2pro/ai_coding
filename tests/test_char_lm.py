import numpy as np

from data.tokenizer import CharTokenizer
from experiments.char_lm_tensor import train_char_lm
from models.char_lm import CharBigramLanguageModel, cross_entropy, generate, one_hot
from tinygrad.tensor import Tensor


def test_one_hot_encodes_token_ids() -> None:
    encoded = one_hot(np.array([[0, 2], [1, 0]]), vocab_size=3)

    assert encoded.data.shape == (4, 3)
    np.testing.assert_allclose(
        encoded.data,
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
    )


def test_cross_entropy_is_lower_for_correct_logits() -> None:
    labels = Tensor([[0.0], [1.0]])
    good_logits = Tensor([[4.0, -4.0], [-4.0, 4.0]])
    bad_logits = Tensor([[-4.0, 4.0], [4.0, -4.0]])

    good_loss = cross_entropy(good_logits, labels)
    bad_loss = cross_entropy(bad_logits, labels)

    assert float(good_loss.data) < float(bad_loss.data)


def test_char_lm_trains_and_generates_alternating_pattern() -> None:
    text = "ab" * 64
    model, tokenizer, losses = train_char_lm(
        text=text,
        context_length=4,
        embedding_dim=8,
        epochs=100,
        lr=0.05,
        batch_size=16,
        log_every=0,
    )

    assert tokenizer.vocab_size == 2
    assert losses[-1] < losses[0]
    assert losses[-1] < 1e-4
    assert generate(model, tokenizer, start="a", max_new_chars=7) == "abababab"


def test_char_lm_forward_shape() -> None:
    tokenizer = CharTokenizer.from_text("abc")
    model = CharBigramLanguageModel(vocab_size=tokenizer.vocab_size, embedding_dim=5, seed=0)
    logits = model(Tensor([[0.0, 1.0, 2.0]]))

    assert logits.data.shape == (3, 3)
