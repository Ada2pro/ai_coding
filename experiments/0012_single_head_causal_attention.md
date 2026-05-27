# 0012: 单头 Causal Self-Attention

## 目标

实现 Transformer 的核心前置组件：单头 causal self-attention。

## 实现

- `tinygrad/tensor.py`
  - `Tensor.transpose`
  - `Tensor.T`
  - `Tensor.softmax`
- `models/attention.py`
  - `causal_mask`
  - `scaled_dot_product_attention`
  - `SingleHeadSelfAttention`
- `tests/test_attention.py`
  - causal mask 检查
  - attention 权重行和为 1
  - 未来位置权重为 0
  - 输出 shape 和 backward 检查
  - 修改未来 token 不影响过去输出

## 核心公式

```text
Q = X @ Wq
K = X @ Wk
V = X @ Wv

scores = Q @ K.T / sqrt(d)
scores = scores + causal_mask
weights = softmax(scores)
out = weights @ V
```

causal mask 保证第 `t` 个位置不能看见 `t+1` 之后的 token。

## 验证

```text
pytest -q
52 passed in 5.46s
```

## 结论

单头 causal self-attention 已经跑通。下一步可以加入 position embedding、residual、LayerNorm 和 feed-forward，逐步组成 Transformer block。

