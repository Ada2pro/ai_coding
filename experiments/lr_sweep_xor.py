"""Run a small learning-rate sweep for the XOR MLP."""

from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from tinygrad.mlp_numpy import NumpyMLP, mse_loss, xor_data
from training.optim import SGD


def run_once(lr: float, epochs: int = 10_000) -> tuple[float, float, list[int]]:
    x, y = xor_data()
    model = NumpyMLP(input_size=2, hidden_size=4, output_size=1, seed=0)
    optimizer = SGD(lr=lr)

    initial_loss = mse_loss(model.forward(x)[0], y)

    for _ in range(epochs):
        _, cache = model.forward(x)
        grads = model.backward(y, cache)
        optimizer.step(model.parameters(), grads)

    final_loss = mse_loss(model.forward(x)[0], y)
    labels = model.predict(x).ravel().tolist()
    return initial_loss, final_loss, labels


def main() -> None:
    print("lr     initial_loss  final_loss  predicted_labels")
    for lr in [0.01, 0.05, 0.1, 0.5, 1.0]:
        initial_loss, final_loss, labels = run_once(lr)
        print(f"{lr:<6} {initial_loss:.6f}      {final_loss:.6f}    {labels}")


if __name__ == "__main__":
    main()
