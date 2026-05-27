# 0011: 字符级 RNN 语言模型

## 目标

在 bigram 字符模型之后，实现一个能使用上下文状态的简单 RNN 语言模型，并比较它和 bigram 的生成效果。

## 实现

- `models/char_rnn.py`
  - `CharRNNLanguageModel`
  - `sequence_cross_entropy`
  - `generate`
- `experiments/char_rnn_tensor.py`
  - 训练 RNN
  - 训练 bigram
  - 对比生成结果
- `tests/test_char_rnn.py`
  - forward shape
  - sequence loss backward
  - 上下文相关模式训练

## 模型结构

每个时间步：

```text
token_t -> embedding_t
h_t = tanh(embedding_t @ Wxh + h_{t-1} @ Whh + b_h)
logits_t = h_t @ Why + b_y
```

相比 bigram：

```text
bigram: 当前字符 -> 下一个字符
RNN: 当前字符 + 历史 hidden state -> 下一个字符
```

## 对比任务

训练文本：

```text
aab aab aab ...
```

这个模式里，字符 `a` 的下一个字符有时是 `a`，有时是 `b`。bigram 只看当前字符，因此无法可靠地区分这两种情况；RNN 可以通过 hidden state 记住当前处于周期的哪个位置。

## 结果

RNN：

```text
epoch=    1 loss=0.269398
epoch=  120 loss=0.077857

RNN generated:
abaabaabaabaabaabaabaabaabaabaa
```

Bigram 对比：

```text
Bigram generated:
ababababababababab

RNN generated:
abaabaabaabaabaaba
```

## 验证

```text
pytest -q
46 passed in 5.43s
```

## 结论

RNN 已经能利用 hidden state 建模上下文相关模式。下一步可以继续向 Transformer 的 causal self-attention 过渡。

