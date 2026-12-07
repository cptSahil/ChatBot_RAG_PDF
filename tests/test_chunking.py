
import pytest

from app.services.chunking import split_text


def test_split_text_returns_one_chunk_for_short_text():
    text = "This is a short document."

    chunks = split_text(text, chunk_size=100, overlap=20)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_split_text_returns_multiple_chunks_for_long_text():
    text = " ".join(["Python automation testing"] * 20)

    chunks = split_text(text, chunk_size=50, overlap=10)

    assert len(chunks) > 1


def test_split_text_normalizes_whitespace():
    text = "Hello     world\n\nPython"

    chunks = split_text(text)

    assert chunks == ["Hello world Python"]


def test_split_text_rejects_zero_chunk_size():
    with pytest.raises(ValueError):
        split_text("Hello world", chunk_size=0)


def test_split_text_rejects_negative_overlap():
    with pytest.raises(ValueError):
        split_text("Hello world", chunk_size=20, overlap=-1)


def test_split_text_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError):
        split_text("Hello world", chunk_size=20, overlap=20)


def test_split_text_rejects_overlap_greater_than_chunk_size():
    with pytest.raises(ValueError):
        split_text("Hello world", chunk_size=20, overlap=25)


def test_split_text_does_not_return_empty_chunks():
    text = "   Python automation testing   "

    chunks = split_text(text, chunk_size=10, overlap=2)

    assert all(chunk.strip() for chunk in chunks)


def test_split_text_handles_empty_input():
    chunks = split_text("")

    assert chunks == []


def test_split_text_preserves_overlap():
    text = "one two three four five six seven eight"

    chunks = split_text(text, chunk_size=20, overlap=5)

    assert len(chunks) > 1
    assert chunks[0].split()[-1] in chunks[1].split()
