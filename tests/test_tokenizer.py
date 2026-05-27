import pytest

from data.tokenizer import CharTokenizer


def test_char_tokenizer_encode_decode_roundtrip() -> None:
    text = "hello\nworld"
    tokenizer = CharTokenizer.from_text(text)

    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    assert decoded == text
    assert tokenizer.vocab_size == len(set(text))


def test_char_tokenizer_vocab_is_stable_sorted_chars() -> None:
    tokenizer = CharTokenizer.from_text("bca")

    assert tokenizer.stoi == {"a": 0, "b": 1, "c": 2}
    assert tokenizer.decode([0, 1, 2]) == "abc"


def test_char_tokenizer_rejects_unknown_character_and_id() -> None:
    tokenizer = CharTokenizer.from_text("abc")

    with pytest.raises(ValueError):
        tokenizer.encode("abcd")

    with pytest.raises(ValueError):
        tokenizer.decode([99])

