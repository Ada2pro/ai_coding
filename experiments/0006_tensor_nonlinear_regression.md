# 0006: Tensor MLP 非线性回归

## 目标

用带非线性激活的 Tensor MLP 拟合一个简单非线性函数：

```text
y = x^2 + 0.5x - 0.25
```

这一步和 `0005` 的线性回归不同。线性回归只需要 `Linear(1, 1)`，而这里需要隐藏层和 `tanh` 激活来表达弯曲的函数形状。

## 实现

- `tinygrad/nn_tensor.py`
  - 新增 `TensorRegressionMLP`
  - 结构：`Linear -> tanh -> Linear`
- `experiments/nonlinear_regression_tensor.py`
  - 构造非线性数据
  - 使用 `DataLoader`
  - 使用 `Trainer`
  - 使用 `TensorSGD`
- `tests/test_nonlinear_regression.py`
  - 验证 loss 下降并达到可接受误差

## 训练设置

- 数据：128 个点，`x` 均匀分布在 `[-1, 1]`
- 标签：`y = x^2 + 0.5x - 0.25`
- 模型：`TensorRegressionMLP(1, 16, 1)`
- loss：MSE
- 优化器：TensorSGD
- 学习率：0.05
- batch size：32
- 训练轮数：1000

## 结果

```text
epoch=    1 loss=0.129659
epoch= 1000 loss=0.001781

x=-1.00 target=+0.2500 pred=+0.1262
x=-0.50 target=-0.2500 pred=-0.1942
x=+0.00 target=-0.2500 pred=-0.2767
x=+0.50 target=+0.2500 pred=+0.2653
x=+1.00 target=+1.2500 pred=+1.1438
```

## 结论

Tensor MLP 已经可以通过 `tanh` 隐藏层拟合非线性函数。这个实验说明当前训练基础设施可以处理比线性回归更复杂的函数近似任务。

