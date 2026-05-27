# 0005: Tensor Trainer 线性回归

## 目标

实现基础训练设施，并用 Tensor autograd 拟合线性函数：

```text
y = 2x + 3
```

## 实现

- `data/dataloader.py`
  - `TensorDataset`
  - `DataLoader`
- `training/trainer.py`
  - 通用 Tensor 训练循环
- `experiments/linear_regression_tensor.py`
  - 线性回归实验脚本

## 训练设置

- 数据：64 个点，`x` 均匀分布在 `[-1, 1]`
- 标签：`y = 2x + 3`
- 模型：`Linear(1, 1)`
- loss：MSE
- 优化器：TensorSGD
- 学习率：0.1
- batch size：16
- 训练轮数：200

## 验收标准

- loss 明显下降。
- 学到的权重接近 `2`。
- 学到的偏置接近 `3`。
- pytest 自动验证训练结果。

## 结果

```text
epoch=    1 loss=6.244088
epoch=  200 loss=0.000000

learned weight: [2.]
learned bias: [3.]
initial/final loss: 6.244088 -> 0.000000
```

## 结论

`TensorDataset`、`DataLoader`、`Trainer` 和 `TensorSGD` 可以组成一个完整的训练流程。这个实验说明当前 Tensor autograd 不只可以训练 XOR，也可以通过通用训练循环拟合一个简单连续函数。
