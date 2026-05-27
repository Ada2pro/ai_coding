"""Tiny neural-network building blocks using scalar Value autograd."""

from __future__ import annotations

import random
from pathlib import Path
import sys
from collections.abc import Iterable, Sequence

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from tinygrad.value import Value
from training.optim import ValueSGD


Scalar = float | Value


class Neuron:
    """A single neuron: weighted sum plus optional activation."""

    def __init__(
        self,
        input_size: int,
        activation: str = "tanh",
        rng: random.Random | None = None,
    ) -> None:
        rng = rng or random.Random()
        self.w = [Value(rng.uniform(-1.0, 1.0), label=f"w{i}") for i in range(input_size)]
        self.b = Value(0.0, label="b")
        self.activation = activation

    def __call__(self, x: Sequence[Scalar]) -> Value:
        out = sum((wi * xi for wi, xi in zip(self.w, x, strict=True)), self.b)

        if self.activation == "tanh":
            return out.tanh()
        if self.activation == "sigmoid":
            return out.sigmoid()
        if self.activation == "relu":
            return out.relu()
        if self.activation == "linear":
            return out
        raise ValueError(f"unknown activation: {self.activation}")

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class Layer:
    """A layer is a list of neurons that all receive the same inputs."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        activation: str = "tanh",
        rng: random.Random | None = None,
    ) -> None:
        rng = rng or random.Random()
        self.neurons = [Neuron(input_size, activation=activation, rng=rng) for _ in range(output_size)]

    def __call__(self, x: Sequence[Scalar]) -> list[Value]:
        return [neuron(x) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [param for neuron in self.neurons for param in neuron.parameters()]


class MLP:
    """A multi-layer perceptron composed of scalar Value neurons."""

    def __init__(
        self,
        input_size: int,
        layer_sizes: Sequence[int],
        activations: Sequence[str] | None = None,
        seed: int = 0,
    ) -> None:
        if activations is None:
            activations = ["tanh"] * len(layer_sizes)
        if len(activations) != len(layer_sizes):
            raise ValueError("activations must match layer_sizes length")

        rng = random.Random(seed)
        sizes = [input_size, *layer_sizes]
        self.layers = [
            Layer(sizes[i], sizes[i + 1], activation=activations[i], rng=rng)
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x: Sequence[Scalar]) -> list[Value]:
        out = list(x)
        for layer in self.layers:
            out = layer(out)
        return out

    def parameters(self) -> list[Value]:
        return [param for layer in self.layers for param in layer.parameters()]

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = 0.0


def xor_data() -> tuple[list[list[float]], list[float]]:
    return (
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        [0.0, 1.0, 1.0, 0.0],
    )


def mse_loss(predictions: Iterable[Value], targets: Iterable[float]) -> Value:
    losses = [(pred - target) ** 2 for pred, target in zip(predictions, targets, strict=True)]
    return sum(losses, Value(0.0)) / len(losses)


def train_xor_with_value(
    epochs: int = 10_000,
    lr: float = 0.5,
    hidden_size: int = 4,
    seed: int = 0,
    log_every: int = 1_000,
) -> MLP:
    x_train, y_train = xor_data()
    model = MLP(
        input_size=2,
        layer_sizes=[hidden_size, 1],
        activations=["tanh", "sigmoid"],
        seed=seed,
    )
    optimizer = ValueSGD(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        predictions = [model(x)[0] for x in x_train]
        loss = mse_loss(predictions, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"epoch={epoch:5d} loss={loss.data:.6f}")

    return model


def predict_proba(model: MLP, x: Sequence[float]) -> float:
    return model(x)[0].data


def predict(model: MLP, x: Sequence[float]) -> int:
    return int(predict_proba(model, x) >= 0.5)


if __name__ == "__main__":
    x_train, y_train = xor_data()
    trained_model = train_xor_with_value()

    print("\ninputs:")
    print(x_train)
    print("\ntargets:")
    print(y_train)
    print("\npredicted probabilities:")
    print([round(predict_proba(trained_model, x), 4) for x in x_train])
    print("\npredicted labels:")
    print([predict(trained_model, x) for x in x_train])
