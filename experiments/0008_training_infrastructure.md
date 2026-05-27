# 0008: 训练基础设施补齐

## 目标

补齐阶段 3 的基础训练组件：

- evaluation metrics
- validation loop
- checkpoint save/load
- learning-rate scheduler

## 实现

- `evaluation/metrics.py`
  - `mse`
  - `binary_accuracy`
- `training/trainer.py`
  - `Trainer.fit(..., val_loader=..., metrics=..., scheduler=...)`
  - `Trainer.evaluate(...)`
  - `TrainHistory.losses`
  - `TrainHistory.val_losses`
  - `TrainHistory.metrics`
  - `TrainHistory.learning_rates`
- `training/checkpoint.py`
  - `save_checkpoint`
  - `load_checkpoint`
- `training/scheduler.py`
  - `ConstantLR`
  - `StepLR`
  - `CosineDecayLR`

## 验证

新增测试覆盖：

- metric 数值正确性
- validation loss 和 metric 记录
- checkpoint 保存和恢复参数
- checkpoint shape mismatch 检查
- scheduler 学习率变化

测试结果：

```text
pytest -q
33 passed in 5.25s
```

## 结论

当前训练系统已经具备基础闭环：

```text
Dataset -> DataLoader -> Trainer -> Optimizer -> Scheduler
                               |
                               -> Validation -> Metrics
                               -> Checkpoint
```

下一步可以开始阶段 4：字符级 tokenizer 和 next-token prediction 数据管线。

