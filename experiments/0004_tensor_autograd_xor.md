# 0004: Tensor Autograd MLP 训练 XOR

## 目标

用 ndarray 版 `Tensor` 自动求导实现 MLP，并训练 XOR。

## 实现

- `tinygrad/tensor.py`
  - NumPy ndarray 数据容器。
  - 支持基础算子和反向传播。
  - 支持广播梯度回收。
- `tinygrad/nn_tensor.py`
  - `Linear`
  - `TensorMLP`
  - `mse_loss`
  - `train_xor_with_tensor`
- `training/optim.py`
  - `TensorSGD`

## 模型配置

- 输入维度：2
- 隐藏层：4 个神经元，`tanh`
- 输出层：1 个神经元，`sigmoid`
- loss：MSE
- 优化器：TensorSGD

## 训练配置

- 学习率：0.5
- 训练轮数：10000
- 随机种子：0

## 结果

- 初始 loss：0.250001
- 最终 loss：0.000093
- 最终预测概率：`[0.0055, 0.9899, 0.9898, 0.0117]`
- 最终预测标签：`[0, 1, 1, 0]`

## 结论

`Tensor` 版自动求导可以用矩阵运算训练 XOR，不再需要手写整层 backward，也不需要像 `Value` 版那样逐标量组织神经元。这个版本更接近真实深度学习框架的核心形式：

```text
Tensor 运算构建计算图
loss.backward() 自动求梯度
optimizer.step() 更新参数
```

