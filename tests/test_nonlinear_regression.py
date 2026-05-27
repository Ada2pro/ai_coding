import numpy as np

from experiments.nonlinear_regression_tensor import (
    make_nonlinear_regression_data,
    predict,
    train_nonlinear_regression,
)


def test_tensor_mlp_fits_nonlinear_regression() -> None:
    model, losses = train_nonlinear_regression(epochs=1_000, lr=0.05, batch_size=32, log_every=0)
    x_eval, y_eval = make_nonlinear_regression_data(n=128)
    y_pred = predict(model, x_eval)
    mse = np.mean((y_pred - y_eval) ** 2)

    assert losses[-1] < losses[0]
    assert losses[-1] < 0.003
    assert mse < 0.003

