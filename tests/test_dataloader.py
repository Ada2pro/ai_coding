import numpy as np
import pytest

from data.dataloader import DataLoader, TensorDataset


def test_tensor_dataset_requires_matching_first_dimension() -> None:
    with pytest.raises(ValueError):
        TensorDataset([[1.0], [2.0]], [[1.0]])


def test_dataloader_batches_without_shuffle() -> None:
    dataset = TensorDataset(np.arange(5).reshape(-1, 1), np.arange(5).reshape(-1, 1) * 2)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    batches = list(loader)

    assert len(loader) == 3
    assert [batch[0].data.shape[0] for batch in batches] == [2, 2, 1]
    np.testing.assert_allclose(batches[0][0].data.ravel(), [0.0, 1.0])
    np.testing.assert_allclose(batches[-1][1].data.ravel(), [8.0])


def test_dataloader_shuffle_is_deterministic_for_first_epoch() -> None:
    dataset = TensorDataset(np.arange(6).reshape(-1, 1))
    loader_a = DataLoader(dataset, batch_size=3, shuffle=True, seed=123)
    loader_b = DataLoader(dataset, batch_size=3, shuffle=True, seed=123)

    order_a = np.concatenate([batch[0].data.ravel() for batch in loader_a])
    order_b = np.concatenate([batch[0].data.ravel() for batch in loader_b])

    np.testing.assert_allclose(order_a, order_b)
    assert order_a.tolist() != [0, 1, 2, 3, 4, 5]

