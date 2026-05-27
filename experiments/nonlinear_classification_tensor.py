"""Train a Tensor MLP on a 2D nonlinear binary classification task."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataloader import DataLoader, TensorDataset
from tinygrad.nn_tensor import TensorMLP, binary_cross_entropy
from tinygrad.tensor import Tensor
from training.optim import TensorAdam
from training.trainer import Trainer


def make_circle_classification_data(n: int = 256, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, 2))
    radius_squared = np.sum(x**2, axis=1, keepdims=True)
    y = (radius_squared > 0.45).astype(float)
    return x, y


def accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    labels = (pred >= 0.5).astype(float)
    return float(np.mean(labels == target))


def train_circle_classifier(
    epochs: int = 300,
    lr: float = 0.03,
    batch_size: int = 32,
    hidden_size: int = 16,
    log_every: int = 50,
) -> tuple[TensorMLP, list[float], float]:
    x, y = make_circle_classification_data()
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, seed=0)

    model = TensorMLP(input_size=2, hidden_size=hidden_size, output_size=1, seed=0)
    optimizer = TensorAdam(model.parameters(), lr=lr)
    trainer = Trainer(model=model, optimizer=optimizer, loss_fn=binary_cross_entropy)
    history = trainer.fit(dataloader, epochs=epochs, log_every=log_every)
    final_accuracy = accuracy(model(Tensor(x)).data, y)
    return model, history.losses, final_accuracy


if __name__ == "__main__":
    trained_model, losses, final_accuracy = train_circle_classifier()
    x_eval, y_eval = make_circle_classification_data(n=8, seed=42)
    pred = trained_model(Tensor(x_eval)).data

    print("\ninitial/final loss:")
    print(f"{losses[0]:.6f} -> {losses[-1]:.6f}")
    print("\nfinal accuracy:")
    print(f"{final_accuracy:.4f}")
    print("\nsample predictions:")
    for point, target, prob in zip(x_eval, y_eval.ravel(), pred.ravel(), strict=True):
        print(f"x={point.round(3).tolist()} target={int(target)} prob={prob:.4f}")
