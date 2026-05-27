"""Learning-rate schedulers."""

from __future__ import annotations

import math


class ConstantLR:
    """Keep the optimizer learning rate fixed."""

    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_step = 0

    def step(self) -> float:
        self.last_step += 1
        self.optimizer.lr = self.base_lr
        return self.optimizer.lr


class StepLR:
    """Multiply learning rate by gamma every step_size scheduler steps."""

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1) -> None:
        if step_size <= 0:
            raise ValueError("step_size must be positive")
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.step_size = step_size
        self.gamma = gamma
        self.last_step = 0

    def step(self) -> float:
        self.last_step += 1
        factor = self.gamma ** (self.last_step // self.step_size)
        self.optimizer.lr = self.base_lr * factor
        return self.optimizer.lr


class CosineDecayLR:
    """Cosine decay from base_lr to min_lr over total_steps."""

    def __init__(self, optimizer, total_steps: int, min_lr: float = 0.0) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.last_step = 0

    def step(self) -> float:
        self.last_step += 1
        progress = min(self.last_step, self.total_steps) / self.total_steps
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        self.optimizer.lr = self.min_lr + (self.base_lr - self.min_lr) * cosine
        return self.optimizer.lr

