import math

from tinygrad.nn_tensor import Linear
from training.optim import TensorSGD
from training.scheduler import ConstantLR, CosineDecayLR, StepLR


def test_constant_lr_keeps_learning_rate_fixed() -> None:
    optimizer = TensorSGD(Linear(1, 1).parameters(), lr=0.1)
    scheduler = ConstantLR(optimizer)

    assert scheduler.step() == 0.1
    assert scheduler.step() == 0.1
    assert optimizer.lr == 0.1


def test_step_lr_decays_at_interval() -> None:
    optimizer = TensorSGD(Linear(1, 1).parameters(), lr=0.1)
    scheduler = StepLR(optimizer, step_size=2, gamma=0.5)

    lrs = [scheduler.step(), scheduler.step(), scheduler.step(), scheduler.step()]

    assert lrs == [0.1, 0.05, 0.05, 0.025]


def test_cosine_decay_lr_reaches_min_lr() -> None:
    optimizer = TensorSGD(Linear(1, 1).parameters(), lr=0.1)
    scheduler = CosineDecayLR(optimizer, total_steps=2, min_lr=0.01)

    first = scheduler.step()
    second = scheduler.step()

    assert 0.01 < first < 0.1
    assert math.isclose(second, 0.01)

