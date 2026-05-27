"""Train a Tensor MLP on a small nonlinear regression task."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataloader import DataLoader, TensorDataset
from tinygrad.nn_tensor import TensorRegressionMLP, mse_loss
from tinygrad.tensor import Tensor
from training.optim import TensorSGD
from training.trainer import Trainer


def make_nonlinear_regression_data(n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n).reshape(-1, 1)
    y = x**2 + 0.5 * x - 0.25
    return x, y


def train_nonlinear_regression(
    epochs: int = 1_000,
    lr: float = 0.05,
    batch_size: int = 32,
    hidden_size: int = 16,
    log_every: int = 100,
) -> tuple[TensorRegressionMLP, list[float]]:
    x, y = make_nonlinear_regression_data()
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, seed=0)

    model = TensorRegressionMLP(input_size=1, hidden_size=hidden_size, output_size=1, seed=0)
    optimizer = TensorSGD(model.parameters(), lr=lr)
    trainer = Trainer(model=model, optimizer=optimizer, loss_fn=mse_loss)
    history = trainer.fit(dataloader, epochs=epochs, log_every=log_every)
    return model, history.losses


def predict(model: TensorRegressionMLP, x: np.ndarray) -> np.ndarray:
    return model(Tensor(x)).data


if __name__ == "__main__":
    trained_model, losses = train_nonlinear_regression()
    x_eval, y_eval = make_nonlinear_regression_data(n=5)
    y_pred = predict(trained_model, x_eval)

    print("\ninitial/final loss:")
    print(f"{losses[0]:.6f} -> {losses[-1]:.6f}")
    print("\nsample predictions:")
    for x_value, target, pred in zip(x_eval.ravel(), y_eval.ravel(), y_pred.ravel(), strict=True):
        print(f"x={x_value:+.2f} target={target:+.4f} pred={pred:+.4f}")
