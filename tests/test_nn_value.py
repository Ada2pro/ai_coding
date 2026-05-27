from tinygrad.nn_value import MLP, mse_loss, predict, train_xor_with_value, xor_data


def test_value_mlp_parameter_count() -> None:
    model = MLP(input_size=2, layer_sizes=[4, 1], activations=["tanh", "sigmoid"], seed=0)

    # Hidden layer: 4 neurons * (2 weights + 1 bias) = 12.
    # Output layer: 1 neuron * (4 weights + 1 bias) = 5.
    assert len(model.parameters()) == 17


def test_value_mlp_trains_xor_with_loss_backward() -> None:
    x_train, y_train = xor_data()
    model = train_xor_with_value(epochs=3_000, lr=0.5, seed=0, log_every=0)

    predictions = [predict(model, x) for x in x_train]
    probabilities = [model(x)[0] for x in x_train]
    final_loss = mse_loss(probabilities, y_train)

    assert predictions == [0, 1, 1, 0]
    assert final_loss.data < 0.01
