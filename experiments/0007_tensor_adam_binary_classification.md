# 0007: TensorAdam 二维非线性分类

## 目标

实现 Adam、`Tensor.log()` 和 binary cross entropy，然后训练一个二维非线性二分类任务。

## 实现

- `training/optim.py`
  - 新增 `TensorAdam`
- `tinygrad/tensor.py`
  - 新增 `Tensor.log()`
- `tinygrad/nn_tensor.py`
  - 新增 `binary_cross_entropy`
- `experiments/nonlinear_classification_tensor.py`
  - 构造二维圆形分类数据
  - 使用 `TensorMLP`
  - 使用 `TensorAdam`

## 数据

输入点从二维平面 `[-1, 1] x [-1, 1]` 采样。

标签规则：

```text
x0^2 + x1^2 > 0.45 -> 1
otherwise -> 0
```

这个任务不是线性可分的，需要非线性隐藏层才能学好。

## 训练配置

- 模型：`TensorMLP(input_size=2, hidden_size=16, output_size=1)`
- hidden activation：`tanh`
- output activation：`sigmoid`
- loss：binary cross entropy
- optimizer：TensorAdam
- learning rate：0.03
- batch size：32
- epochs：300

## 结果

```text
epoch=    1 loss=0.680963
epoch=  300 loss=0.033428

final accuracy:
0.9961
```

## 结论

Adam 和 binary cross entropy 已经可以支持一个非线性二分类任务。相比前面的 MSE 回归，这一步开始接近真实分类模型训练流程。

