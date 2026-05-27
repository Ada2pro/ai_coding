"""Simple optimizers used by the handwritten models."""

from __future__ import annotations

import numpy as np

from tinygrad.tensor import Tensor
from tinygrad.value import Value


Array = np.ndarray


class SGD:
    """Plain stochastic gradient descent.

    Parameter update rule:

        parameter = parameter - lr * gradient
    """

    def __init__(self, lr: float) -> None:
        self.lr = lr

    def step(self, params: dict[str, Array], grads: dict[str, Array]) -> None:
        """Update params in-place using their matching gradients."""
        for name, param in params.items():
            param -= self.lr * grads[name]


class ValueSGD:
    """SGD optimizer for scalar Value parameters."""

    def __init__(self, params: list[Value], lr: float) -> None:
        self.params = params
        self.lr = lr

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = 0.0

    def step(self) -> None:
        for param in self.params:
            param.data -= self.lr * param.grad


class TensorSGD:
    """SGD optimizer for Tensor parameters."""

    def __init__(self, params: list[Tensor], lr: float) -> None:
        self.params = params
        self.lr = lr

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = np.zeros_like(param.data)

    def step(self) -> None:
        for param in self.params:
            param.data -= self.lr * param.grad


class TensorAdam:
    """Adam optimizer for Tensor parameters."""

    def __init__(
        self,
        params: list[Tensor],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(param.data) for param in params]
        self.v = [np.zeros_like(param.data) for param in params]

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = np.zeros_like(param.data)

    def step(self) -> None:
        self.t += 1

        for i, param in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * param.grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (param.grad**2)

            m_hat = self.m[i] / (1.0 - self.beta1**self.t)
            v_hat = self.v[i] / (1.0 - self.beta2**self.t)
            param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
