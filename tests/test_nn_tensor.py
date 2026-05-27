import numpy as np

from tinygrad.nn_tensor import TensorMLP, mse_loss, predict, train_xor_with_tensor, xor_data


def test_tensor_mlp_parameter_shapes() -> None:
    model = TensorMLP(input_size=2, hidden_size=4, output_size=1, seed=0)
    w1, b1, w2, b2 = model.parameters()

    assert w1.data.shape == (2, 4)
    assert b1.data.shape == (1, 4)
    assert w2.data.shape == (4, 1)
    assert b2.data.shape == (1, 1)


def test_tensor_mlp_trains_xor() -> None:
    x_train, y_train = xor_data()
    model = train_xor_with_tensor(epochs=10_000, lr=0.5, seed=0, log_every=0)

    final_pred = model(x_train)
    final_loss = mse_loss(final_pred, y_train)

    np.testing.assert_array_equal(predict(model, x_train), y_train.data.astype(int))
    assert float(final_loss.data) < 0.01
