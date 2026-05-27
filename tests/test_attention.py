import numpy as np

from models.attention import SingleHeadSelfAttention, causal_mask, scaled_dot_product_attention
from tinygrad.tensor import Tensor


def test_causal_mask_blocks_future_positions() -> None:
    mask = causal_mask(4)

    np.testing.assert_allclose(np.diag(mask.data), np.zeros(4))
    assert mask.data[0, 1] < -1e8
    assert mask.data[0, 3] < -1e8
    assert mask.data[3, 0] == 0.0


def test_scaled_dot_product_attention_weights_are_causal() -> None:
    q = Tensor(np.eye(3))
    k = Tensor(np.eye(3))
    v = Tensor(np.eye(3))

    out, weights = scaled_dot_product_attention(q, k, v, mask=causal_mask(3))

    assert out.data.shape == (3, 3)
    np.testing.assert_allclose(weights.data.sum(axis=1), np.ones(3))
    np.testing.assert_allclose(weights.data[np.triu_indices(3, k=1)], np.zeros(3), atol=1e-8)


def test_single_head_attention_output_shape_and_backward() -> None:
    attention = SingleHeadSelfAttention(embed_dim=4, head_dim=3, seed=0)
    x = Tensor(np.arange(20, dtype=float).reshape(5, 4) / 10.0)

    out, weights = attention.forward_with_weights(x)
    loss = out.mean()
    loss.backward()

    assert out.data.shape == (5, 4)
    assert weights.data.shape == (5, 5)
    assert any(np.any(param.grad != 0.0) for param in attention.parameters())


def test_causal_attention_past_output_ignores_future_token_changes() -> None:
    attention = SingleHeadSelfAttention(embed_dim=4, head_dim=3, seed=0)
    x_data = np.arange(16, dtype=float).reshape(4, 4) / 10.0
    changed_future = x_data.copy()
    changed_future[3] += 100.0

    out_a = attention(Tensor(x_data)).data
    out_b = attention(Tensor(changed_future)).data

    np.testing.assert_allclose(out_a[:3], out_b[:3], atol=1e-8)
    assert not np.allclose(out_a[3], out_b[3])

