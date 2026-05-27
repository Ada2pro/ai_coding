# 0010: 最小字符级语言模型闭环

## 目标

跑通最小字符级语言模型训练闭环：

```text
CharTokenizer
-> LanguageModelingDataset
-> Embedding
-> Linear classifier
-> Cross Entropy
-> 训练
-> 生成字符
```

## 实现

- `models/char_lm.py`
  - `Embedding`
  - `CharBigramLanguageModel`
  - `cross_entropy`
  - `generate`
- `experiments/char_lm_tensor.py`
  - 构造字符级语料
  - 构造 tokenizer 和 LM dataset
  - 使用 DataLoader、Trainer、TensorAdam 训练
- `tests/test_char_lm.py`
  - one-hot 编码测试
  - cross entropy 测试
  - 训练和生成测试

## 模型说明

当前模型是 bigram 语言模型：

```text
当前字符 -> embedding -> linear -> 下一个字符概率
```

它还不会真正利用长上下文，`context_length` 中的每个位置是独立预测下一个字符。这个模型的意义是先跑通语言模型训练接口。

## 结果

默认小语料：

```text
epoch=    1 loss=0.890935
epoch=  300 loss=0.641515

generated:
helaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguaguagu
```

确定性 `abab...` 语料：

```text
initial/final loss:
0.371903 -> 0.000001

generated from "a":
abababab
```

## 验证

```text
pytest -q
43 passed in 5.28s
```

## 结论

当前已经完成语言模型的最小训练闭环。下一步需要让模型真正使用上下文，可以先实现一个简单 RNN，再过渡到 Transformer 的 causal self-attention。

