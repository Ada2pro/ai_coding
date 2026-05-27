from experiments.linear_regression_tensor import train_linear_regression
from data.dataloader import DataLoader, TensorDataset
from evaluation.metrics import mse
from tinygrad.nn_tensor import Linear, mse_loss
from training.optim import TensorSGD
from training.trainer import Trainer


def test_trainer_fits_tensor_linear_regression() -> None:
    model, losses = train_linear_regression(epochs=150, lr=0.1, batch_size=16, log_every=0)

    assert losses[-1] < losses[0]
    assert losses[-1] < 1e-6
    assert abs(float(model.w.data[0, 0]) - 2.0) < 1e-3
    assert abs(float(model.b.data[0, 0]) - 3.0) < 1e-3


def test_trainer_records_validation_and_metrics() -> None:
    x = [[-1.0], [0.0], [1.0], [2.0]]
    y = [[1.0], [3.0], [5.0], [7.0]]
    train_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    val_loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    model = Linear(input_size=1, output_size=1, seed=0)
    optimizer = TensorSGD(model.parameters(), lr=0.1)
    trainer = Trainer(model=model, optimizer=optimizer, loss_fn=mse_loss)

    history = trainer.fit(
        train_loader,
        epochs=20,
        val_loader=val_loader,
        metrics={"mse": mse},
    )

    assert len(history.losses) == 20
    assert len(history.val_losses) == 20
    assert len(history.metrics["mse"]) == 20
    assert len(history.learning_rates) == 20
    assert history.val_losses[-1] < history.val_losses[0]
