# 0003: Value Autograd MLP 训练 XOR

## 目标

用标量自动求导 `Value` 实现 `Neuron -> Layer -> MLP`，并用 `loss.backward()` 训练 XOR。

## 实现

- `tinygrad/value.py`
  - 新增 `sigmoid()`。
  - `backward()` 负责自动沿计算图反向传播。
- `tinygrad/nn_value.py`
  - `Neuron`
  - `Layer`
  - `MLP`
  - `train_xor_with_value()`

## 模型配置

- 输入维度：2
- 隐藏层：4 个神经元，`tanh`
- 输出层：1 个神经元，`sigmoid`
- loss：MSE
- 优化：手动 SGD 更新 `param.data -= lr * param.grad`

## 训练配置

- 学习率：0.5
- 训练轮数：10000
- 随机种子：0

## 结果

- 初始 loss：0.253220
- 最终 loss：0.000088
- 最终预测概率：`[0.0059, 0.9910, 0.9897, 0.0114]`
- 最终预测标签：`[0, 1, 1, 0]`

## 结论

`Value` 版 MLP 不需要为模型手写 `backward()`。只要每个标量运算记录自己的局部反向传播规则，最终对 `loss.backward()` 调用一次，就能自动把梯度传回所有权重和偏置。

