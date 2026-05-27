"""Tiny neural-network building blocks using ndarray Tensor autograd."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from tinygrad.tensor import Tensor
from training.optim import TensorSGD


class Linear:
    """A dense layer: y = x @ w + b."""

    def __init__(self, input_size: int, output_size: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.w = Tensor(rng.normal(0.0, 0.5, size=(input_size, output_size)), label="w")
        self.b = Tensor(np.zeros((1, output_size)), label="b")

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.w + self.b

    def parameters(self) -> list[Tensor]:
        return [self.w, self.b]


class TensorMLP:
    """A 2-layer MLP using Tensor autograd."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int = 0) -> None:
        self.layer1 = Linear(input_size, hidden_size, seed=seed)
        self.layer2 = Linear(hidden_size, output_size, seed=seed + 1)

    def __call__(self, x: Tensor) -> Tensor:
        hidden = self.layer1(x).tanh()
        return self.layer2(hidden).sigmoid()

    def parameters(self) -> list[Tensor]:
        return [*self.layer1.parameters(), *self.layer2.parameters()]


class TensorRegressionMLP:
    """A 2-layer MLP for regression: tanh hidden layer, linear output."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int = 0) -> None:
        self.layer1 = Linear(input_size, hidden_size, seed=seed)
        self.layer2 = Linear(hidden_size, output_size, seed=seed + 1)

    def __call__(self, x: Tensor) -> Tensor:
        hidden = self.layer1(x).tanh()
        return self.layer2(hidden)

    def parameters(self) -> list[Tensor]:
        return [*self.layer1.parameters(), *self.layer2.parameters()]


def xor_data() -> tuple[Tensor, Tensor]:
    x = Tensor(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )
    y = Tensor([[0.0], [1.0], [1.0], [0.0]])
    return x, y


def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    return ((pred - target) ** 2).mean()


def binary_cross_entropy(pred: Tensor, target: Tensor, eps: float = 1e-7) -> Tensor:
    pred_safe = pred * (1.0 - 2.0 * eps) + eps
    return -(target * pred_safe.log() + (1.0 - target) * (1.0 - pred_safe).log()).mean()


def train_xor_with_tensor(
    epochs: int = 10_000,
    lr: float = 0.5,
    hidden_size: int = 4,
    seed: int = 0,
    log_every: int = 1_000,
) -> TensorMLP:
    x_train, y_train = xor_data()
    model = TensorMLP(input_size=2, hidden_size=hidden_size, output_size=1, seed=seed)
    optimizer = TensorSGD(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        pred = model(x_train)
        loss = mse_loss(pred, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"epoch={epoch:5d} loss={float(loss.data):.6f}")

    return model


def predict_proba(model: TensorMLP, x: Tensor) -> Tensor:
    return model(x)


def predict(model: TensorMLP, x: Tensor) -> np.ndarray:
    return (predict_proba(model, x).data >= 0.5).astype(int)


if __name__ == "__main__":
    x_train, y_train = xor_data()
    trained_model = train_xor_with_tensor()

    print("\ninputs:")
    print(x_train.data)
    print("\ntargets:")
    print(y_train.data.ravel())
    print("\npredicted probabilities:")
    print(predict_proba(trained_model, x_train).data.round(4).ravel())
    print("\npredicted labels:")
    print(predict(trained_model, x_train).ravel())
