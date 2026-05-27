import numpy as np
import pytest

from data.dataloader import DataLoader
from data.lm_dataset import LanguageModelingDataset
from data.tokenizer import CharTokenizer


def test_language_modeling_dataset_creates_shifted_pairs() -> None:
    tokenizer = CharTokenizer.from_text("abcd")
    dataset = LanguageModelingDataset.from_text("abcd", tokenizer, context_length=2)

    x0, y0 = dataset[0]
    x1, y1 = dataset[1]

    assert len(dataset) == 2
    np.testing.assert_allclose(x0.data, tokenizer.encode("ab"))
    np.testing.assert_allclose(y0.data, tokenizer.encode("bc"))
    np.testing.assert_allclose(x1.data, tokenizer.encode("bc"))
    np.testing.assert_allclose(y1.data, tokenizer.encode("cd"))


def test_language_modeling_dataset_batches_with_dataloader() -> None:
    tokenizer = CharTokenizer.from_text("abcdef")
    dataset = LanguageModelingDataset.from_text("abcdef", tokenizer, context_length=3)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    batch_x, batch_y = next(iter(loader))

    assert batch_x.data.shape == (2, 3)
    assert batch_y.data.shape == (2, 3)
    np.testing.assert_allclose(batch_x.data[0], tokenizer.encode("abc"))
    np.testing.assert_allclose(batch_y.data[0], tokenizer.encode("bcd"))
    np.testing.assert_allclose(batch_x.data[1], tokenizer.encode("bcd"))
    np.testing.assert_allclose(batch_y.data[1], tokenizer.encode("cde"))


def test_language_modeling_dataset_validates_context_length() -> None:
    with pytest.raises(ValueError):
        LanguageModelingDataset([1, 2, 3], context_length=0)

    with pytest.raises(ValueError):
        LanguageModelingDataset([1, 2, 3], context_length=3)

