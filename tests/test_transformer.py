import numpy as np
import pytest

from models.transformer import FeedForward, LayerNorm, PositionEmbedding, TransformerBlock
from tinygrad.tensor import Tensor


def test_position_embedding_shape_and_length_check() -> None:
    pos = PositionEmbedding(max_length=4, embed_dim=6, seed=0)

    embeddings = pos(sequence_length=3)

    assert embeddings.data.shape == (3, 6)
    assert len(pos.parameters()) == 1
    with pytest.raises(ValueError):
        pos(sequence_length=5)


def test_layer_norm_normalizes_each_token_and_backprops() -> None:
    x = Tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 8.0]])
    norm = LayerNorm(embed_dim=3)

    out = norm(x)
    loss = out.sum()
    loss.backward()

    np.testing.assert_allclose(out.data.mean(axis=1), [0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(out.data.var(axis=1), [0.999985, 0.999994], rtol=1e-5)
    assert x.grad.shape == x.data.shape
    assert norm.gamma.grad.shape == norm.gamma.data.shape
    assert norm.beta.grad.shape == norm.beta.data.shape


def test_feed_forward_shape_and_backward() -> None:
    ff = FeedForward(embed_dim=4, hidden_dim=8, seed=0)
    x = Tensor(np.arange(20, dtype=float).reshape(5, 4) / 10.0)

    out = ff(x)
    loss = out.mean()
    loss.backward()

    assert out.data.shape == (5, 4)
    assert any(np.any(param.grad != 0.0) for param in ff.parameters())


def test_transformer_block_shape_and_backward() -> None:
    block = TransformerBlock(embed_dim=4, head_dim=3, ff_hidden_dim=8, seed=0)
    x = Tensor(np.arange(20, dtype=float).reshape(5, 4) / 10.0)

    out = block(x)
    loss = out.mean()
    loss.backward()

    assert out.data.shape == (5, 4)
    assert any(np.any(param.grad != 0.0) for param in block.parameters())


def test_transformer_block_causal_outputs_ignore_future_token_changes() -> None:
    block = TransformerBlock(embed_dim=4, head_dim=3, ff_hidden_dim=8, seed=0)
    x_data = np.arange(16, dtype=float).reshape(4, 4) / 10.0
    changed_future = x_data.copy()
    changed_future[3] += 100.0

    out_a = block(Tensor(x_data)).data
    out_b = block(Tensor(changed_future)).data

    np.testing.assert_allclose(out_a[:3], out_b[:3], atol=1e-8)
    assert not np.allclose(out_a[3], out_b[3])

