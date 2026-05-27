"""A minimal trainer for Tensor models."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from tinygrad.tensor import Tensor


Batch = tuple[Tensor, ...]
LossFn = Callable[[Tensor, Tensor], Tensor]
MetricFn = Callable[[Tensor, Tensor], float]


@dataclass
class TrainHistory:
    losses: list[float]
    val_losses: list[float]
    metrics: dict[str, list[float]]
    learning_rates: list[float]


class Trainer:
    """Run a standard Tensor training loop."""

    def __init__(
        self,
        model: Callable[[Tensor], Tensor],
        optimizer,
        loss_fn: LossFn,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn

    def fit(
        self,
        dataloader: Iterable[Batch],
        epochs: int,
        log_every: int = 0,
        val_loader: Iterable[Batch] | None = None,
        metrics: dict[str, MetricFn] | None = None,
        scheduler=None,
    ) -> TrainHistory:
        if epochs <= 0:
            raise ValueError("epochs must be positive")

        losses: list[float] = []
        val_losses: list[float] = []
        metric_history = {name: [] for name in (metrics or {})}
        learning_rates: list[float] = []

        for epoch in range(1, epochs + 1):
            batch_losses: list[float] = []

            for batch in dataloader:
                x, y = batch
                pred = self.model(x)
                loss = self.loss_fn(pred, y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                batch_losses.append(float(loss.data))

            epoch_loss = sum(batch_losses) / len(batch_losses)
            losses.append(epoch_loss)
            learning_rates.append(float(getattr(self.optimizer, "lr", 0.0)))

            val_loss = None
            if val_loader is not None:
                val_loss, val_metric_values = self.evaluate(val_loader, metrics=metrics)
                val_losses.append(val_loss)
                for name, value in val_metric_values.items():
                    metric_history[name].append(value)

            if scheduler is not None:
                scheduler.step()

            if log_every and (epoch == 1 or epoch % log_every == 0):
                message = f"epoch={epoch:5d} loss={epoch_loss:.6f}"
                if val_loss is not None:
                    message += f" val_loss={val_loss:.6f}"
                for name, values in metric_history.items():
                    if values:
                        message += f" {name}={values[-1]:.6f}"
                print(message)

        return TrainHistory(
            losses=losses,
            val_losses=val_losses,
            metrics=metric_history,
            learning_rates=learning_rates,
        )

    def evaluate(
        self,
        dataloader: Iterable[Batch],
        metrics: dict[str, MetricFn] | None = None,
    ) -> tuple[float, dict[str, float]]:
        batch_losses: list[float] = []
        metric_values = {name: [] for name in (metrics or {})}

        for batch in dataloader:
            x, y = batch
            pred = self.model(x)
            loss = self.loss_fn(pred, y)
            batch_losses.append(float(loss.data))

            for name, metric_fn in (metrics or {}).items():
                metric_values[name].append(metric_fn(pred, y))

        mean_loss = sum(batch_losses) / len(batch_losses)
        mean_metrics = {
            name: sum(values) / len(values)
            for name, values in metric_values.items()
        }
        return mean_loss, mean_metrics
