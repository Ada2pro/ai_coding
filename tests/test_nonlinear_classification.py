from experiments.nonlinear_classification_tensor import train_circle_classifier


def test_tensor_mlp_fits_circle_classification() -> None:
    _, losses, final_accuracy = train_circle_classifier(epochs=300, lr=0.03, batch_size=32, log_every=0)

    assert losses[-1] < losses[0]
    assert losses[-1] < 0.08
    assert final_accuracy > 0.95

