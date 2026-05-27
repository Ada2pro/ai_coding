"""A tiny NumPy MLP for learning XOR.

This file intentionally avoids PyTorch/autograd. Every gradient is written by
hand so the training loop is visible end to end:

    input -> forward -> loss -> backward -> parameter update
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from training.optim import SGD


Array = np.ndarray


def sigmoid(x: Array) -> Array:
    """Map any real number into the range (0, 1)."""
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_grad(y: Array) -> Array:
    """Derivative of sigmoid, using the already-computed sigmoid output."""
    return y * (1.0 - y)


def tanh_grad(y: Array) -> Array:
    """Derivative of tanh, using the already-computed tanh output."""
    return 1.0 - y**2


def mse_loss(pred: Array, target: Array) -> float:
    """Mean squared error: average of (prediction - target)^2."""
    return float(np.mean((pred - target) ** 2))


@dataclass
class ForwardCache:
    """Values saved during forward pass because backward needs them."""

    x: Array
    z1: Array
    a1: Array
    z2: Array
    pred: Array


class NumpyMLP:
    """A 2-layer MLP: input -> tanh hidden layer -> sigmoid output layer."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)

        # Small random weights make early training more stable.
        self.w1 = rng.normal(0.0, 0.5, size=(input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = rng.normal(0.0, 0.5, size=(hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

    def forward(self, x: Array) -> tuple[Array, ForwardCache]:
        """Run the model and return predictions plus cached intermediate values."""
        z1 = x @ self.w1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.w2 + self.b2
        pred = sigmoid(z2)
        cache = ForwardCache(x=x, z1=z1, a1=a1, z2=z2, pred=pred)
        return pred, cache

    def backward(self, target: Array, cache: ForwardCache) -> dict[str, Array]:
        """Compute gradients for all parameters by hand."""
        batch_items = target.size

        # loss = mean((pred - target)^2)
        dloss_dpred = 2.0 * (cache.pred - target) / batch_items

        # pred = sigmoid(z2)
        dloss_dz2 = dloss_dpred * sigmoid_grad(cache.pred)

        # z2 = a1 @ w2 + b2
        grad_w2 = cache.a1.T @ dloss_dz2
        grad_b2 = np.sum(dloss_dz2, axis=0, keepdims=True)
        dloss_da1 = dloss_dz2 @ self.w2.T

        # a1 = tanh(z1)
        dloss_dz1 = dloss_da1 * tanh_grad(cache.a1)

        # z1 = x @ w1 + b1
        grad_w1 = cache.x.T @ dloss_dz1
        grad_b1 = np.sum(dloss_dz1, axis=0, keepdims=True)

        return {
            "w1": grad_w1,
            "b1": grad_b1,
            "w2": grad_w2,
            "b2": grad_b2,
        }

    def parameters(self) -> dict[str, Array]:
        """Return trainable parameters by name."""
        return {
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
        }

    def predict_proba(self, x: Array) -> Array:
        """Return probabilities in the range (0, 1)."""
        pred, _ = self.forward(x)
        return pred

    def predict(self, x: Array) -> Array:
        """Return binary predictions: 0 or 1."""
        return (self.predict_proba(x) >= 0.5).astype(int)


def xor_data() -> tuple[Array, Array]:
    """The classic XOR dataset."""
    x = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )
    y = np.array([[0.0], [1.0], [1.0], [0.0]])
    return x, y


def train_xor(
    epochs: int = 10_000,
    lr: float = 0.5,
    hidden_size: int = 4,
    seed: int = 0,
    log_every: int = 1_000,
) -> NumpyMLP:
    """Train a small MLP on XOR and print progress."""
    x, y = xor_data()
    model = NumpyMLP(input_size=2, hidden_size=hidden_size, output_size=1, seed=seed)
    optimizer = SGD(lr=lr)

    for epoch in range(1, epochs + 1):
        pred, cache = model.forward(x)
        loss = mse_loss(pred, y)
        grads = model.backward(y, cache)
        optimizer.step(model.parameters(), grads)

        if epoch == 1 or epoch % log_every == 0:
            print(f"epoch={epoch:5d} loss={loss:.6f}")

    return model


if __name__ == "__main__":
    x_train, y_train = xor_data()
    trained_model = train_xor()

    print("\ninputs:")
    print(x_train)
    print("\ntargets:")
    print(y_train.ravel())
    print("\npredicted probabilities:")
    print(trained_model.predict_proba(x_train).round(4).ravel())
    print("\npredicted labels:")
    print(trained_model.predict(x_train).ravel())
