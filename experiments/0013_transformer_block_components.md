# 0013: Transformer Block 基础组件

## 目标

在单头 causal self-attention 之后，补齐 Transformer block 所需的基础组件：

- position embedding
- residual connection
- LayerNorm
- feed-forward network

## 实现

- `models/transformer.py`
  - `PositionEmbedding`
  - `LayerNorm`
  - `FeedForward`
  - `TransformerBlock`

## TransformerBlock 结构

```text
x
-> causal self-attention
-> residual add
-> LayerNorm
-> FeedForward
-> residual add
-> LayerNorm
```

当前使用的是单头 attention，后续可以扩展到 multi-head。

## 验证

新增测试：

- position embedding shape 和 max length 检查
- LayerNorm 每个 token 的均值/方差检查
- FeedForward shape 和 backward
- TransformerBlock shape 和 backward
- 修改未来 token 不影响过去位置输出

测试结果：

```text
pytest -q
57 passed in 5.62s
```

## 结论

Transformer block 的核心结构已经具备。下一步可以把 tokenizer、LM dataset、token embedding、position embedding 和 TransformerBlock 串起来，形成一个 tiny GPT 风格字符语言模型。

