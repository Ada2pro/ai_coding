# 0009: 字符级 Tokenizer 和 LM Dataset

## 目标

进入阶段 4，先实现最小语言模型数据管线：

- 字符级 tokenizer
- next-token prediction dataset

## 实现

- `data/tokenizer.py`
  - `CharTokenizer.fit`
  - `CharTokenizer.encode`
  - `CharTokenizer.decode`
  - `CharTokenizer.from_text`
- `data/lm_dataset.py`
  - `LanguageModelingDataset`
  - `LanguageModelingDataset.from_text`
  - 支持单样本索引
  - 支持 batch 索引，可直接配合 `DataLoader`

## 数据格式

给定 token 序列：

```text
[t0, t1, t2, t3, t4]
```

当 `context_length = 3` 时，样本是：

```text
input:  [t0, t1, t2]
label:  [t1, t2, t3]

input:  [t1, t2, t3]
label:  [t2, t3, t4]
```

这就是 next-token prediction 的基础数据形式。

## 验证

新增测试：

- `tests/test_tokenizer.py`
- `tests/test_lm_dataset.py`

测试结果：

```text
pytest -q
39 passed in 5.38s
```

## 结论

当前已经具备训练语言模型前的数据准备基础。下一步可以实现 embedding 和一个最小 next-token prediction 模型。

