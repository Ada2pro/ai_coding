"""Train a Tensor linear model on y = 2x + 3."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataloader import DataLoader, TensorDataset
from tinygrad.nn_tensor import Linear, mse_loss
from training.optim import TensorSGD
from training.trainer import Trainer


def make_linear_regression_data(n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n).reshape(-1, 1)
    y = 2.0 * x + 3.0
    return x, y


def train_linear_regression(
    epochs: int = 200,
    lr: float = 0.1,
    batch_size: int = 16,
    log_every: int = 25,
) -> tuple[Linear, list[float]]:
    x, y = make_linear_regression_data()
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, seed=0)

    model = Linear(input_size=1, output_size=1, seed=0)
    optimizer = TensorSGD(model.parameters(), lr=lr)
    trainer = Trainer(model=model, optimizer=optimizer, loss_fn=mse_loss)
    history = trainer.fit(dataloader, epochs=epochs, log_every=log_every)
    return model, history.losses


if __name__ == "__main__":
    trained_model, losses = train_linear_regression()

    print("\nlearned weight:")
    print(trained_model.w.data.ravel())
    print("\nlearned bias:")
    print(trained_model.b.data.ravel())
    print("\ninitial/final loss:")
    print(f"{losses[0]:.6f} -> {losses[-1]:.6f}")
