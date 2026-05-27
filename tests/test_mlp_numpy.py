import numpy as np

from tinygrad.mlp_numpy import NumpyMLP, mse_loss, xor_data
from training.optim import SGD


def train_for_test(epochs: int = 10_000) -> tuple[NumpyMLP, float, float]:
    x, y = xor_data()
    model = NumpyMLP(input_size=2, hidden_size=4, output_size=1, seed=0)
    optimizer = SGD(lr=0.5)

    initial_pred, initial_cache = model.forward(x)
    initial_loss = mse_loss(initial_pred, y)

    for _ in range(epochs):
        pred, cache = model.forward(x)
        grads = model.backward(y, cache)
        optimizer.step(model.parameters(), grads)

    final_pred, final_cache = model.forward(x)
    final_loss = mse_loss(final_pred, y)

    # Keep cache variables named during development so shape/debug inspection is easy.
    assert initial_cache.pred.shape == (4, 1)
    assert final_cache.pred.shape == (4, 1)

    return model, initial_loss, final_loss


def test_xor_training_loss_goes_down() -> None:
    _, initial_loss, final_loss = train_for_test()

    assert final_loss < initial_loss
    assert final_loss < 0.01


def test_xor_predictions_are_correct() -> None:
    x, y = xor_data()
    model, _, _ = train_for_test()

    predictions = model.predict(x)

    np.testing.assert_array_equal(predictions, y.astype(int))


def test_backward_matches_numerical_gradient() -> None:
    x, y = xor_data()
    model = NumpyMLP(input_size=2, hidden_size=4, output_size=1, seed=0)
    pred, cache = model.forward(x)
    grads = model.backward(y, cache)
    params = model.parameters()
    eps = 1e-5

    checks = {
        "w1": (0, 0),
        "b1": (0, 1),
        "w2": (2, 0),
        "b2": (0, 0),
    }

    for param_name, index in checks.items():
        param = params[param_name]
        original_value = param[index]

        param[index] = original_value + eps
        loss_plus = mse_loss(model.forward(x)[0], y)

        param[index] = original_value - eps
        loss_minus = mse_loss(model.forward(x)[0], y)

        param[index] = original_value
        numerical_grad = (loss_plus - loss_minus) / (2.0 * eps)

        np.testing.assert_allclose(grads[param_name][index], numerical_grad, rtol=1e-4, atol=1e-6)
