
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services import rag


@pytest.fixture
def mock_settings(monkeypatch):
    monkeypatch.setattr(rag.settings, "groq_api_key", "test-api-key")
    monkeypatch.setattr(rag.settings, "groq_model", "test-model")
    monkeypatch.setattr(rag.settings, "top_k", 3)


@pytest.fixture
def mock_embedding(monkeypatch):
    mock = MagicMock(return_value=[[0.1, 0.2, 0.3]])
    monkeypatch.setattr(rag, "embed_texts", mock)
    return mock


@pytest.fixture
def mock_search(monkeypatch):
    mock = MagicMock(return_value=[
        {
            "text": "Python is a programming language.",
            "metadata": {
                "filename": "python.pdf",
                "page": 2
            },
            "distance": 0.1
        }
    ])
    monkeypatch.setattr(rag, "search_chunks", mock)
    return mock


@pytest.fixture
def mock_openai(monkeypatch):
    mock_client = MagicMock()

    mock_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Python is a programming language."
                )
            )
        ]
    )

    mock_client.chat.completions.create.return_value = mock_response

    mock_constructor = MagicMock(return_value=mock_client)
    monkeypatch.setattr(rag, "OpenAI", mock_constructor)

    return mock_constructor, mock_client


def test_answer_question_success(
    mock_settings,
    mock_embedding,
    mock_search,
    mock_openai
):
    answer = rag.answer_question("What is Python?")

    assert answer["answer"] == "Python is a programming language."
    assert len(answer["sources"]) == 1
    assert answer["sources"][0]["filename"] == "python.pdf"
    assert answer["sources"][0]["page"] == 2


def test_answer_question_generates_embedding(
    mock_settings,
    mock_embedding,
    mock_search,
    mock_openai
):
    rag.answer_question("What is Python?")

    mock_embedding.assert_called_once_with(["What is Python?"])


def test_answer_question_searches_vector_database(
    mock_settings,
    mock_embedding,
    mock_search,
    mock_openai
):
    rag.answer_question("What is Python?")

    mock_search.assert_called_once_with([0.1, 0.2, 0.3], 3)


def test_answer_question_sends_context_to_llm(
    mock_settings,
    mock_embedding,
    mock_search,
    mock_openai
):
    _, mock_client = mock_openai

    rag.answer_question("What is Python?")

    mock_client.chat.completions.create.assert_called_once()

    call_args = mock_client.chat.completions.create.call_args
    messages = call_args.kwargs["messages"]

    user_message = messages[1]["content"]

    assert "Python is a programming language." in user_message
    assert "python.pdf" in user_message
    assert "What is Python?" in user_message


def test_answer_question_returns_message_when_database_is_empty(
    mock_settings,
    mock_embedding,
    mock_search,
    mock_openai
):
    mock_search.return_value = []

    answer = rag.answer_question("What is Python?")

    assert answer["answer"] == (
        "No PDF content has been indexed yet. Upload a PDF first."
    )
    assert answer["sources"] == []

    # LLM should not be called when no content is available.
    mock_openai[0].assert_not_called()


def test_answer_question_raises_error_when_api_key_is_missing(
    monkeypatch,
    mock_embedding,
    mock_search,
    mock_openai
):
    monkeypatch.setattr(rag.settings, "groq_api_key", "")

    with pytest.raises(RuntimeError, match="GROQ_API_KEY is missing"):
        rag.answer_question("What is Python?")

    mock_embedding.assert_not_called()
    mock_search.assert_not_called()
    mock_openai[0].assert_not_called()


def test_answer_question_raises_error_when_embedding_fails(
    mock_settings,
    mock_search,
    mock_openai,
    monkeypatch
):
    monkeypatch.setattr(
        rag,
        "embed_texts",
        MagicMock(side_effect=RuntimeError("Embedding failed"))
    )

    with pytest.raises(RuntimeError, match="Embedding failed"):
        rag.answer_question("What is Python?")

    mock_search.assert_not_called()
    mock_openai[0].assert_not_called()


def test_answer_question_raises_error_when_groq_fails(
    mock_settings,
    mock_embedding,
    mock_search,
    monkeypatch
):
    mock_client = MagicMock()

    mock_client.chat.completions.create.side_effect = Exception(
        "Groq API unavailable"
    )

    monkeypatch.setattr(
        rag,
        "OpenAI",
        MagicMock(return_value=mock_client)
    )

    with pytest.raises(Exception, match="Groq API unavailable"):
        rag.answer_question("What is Python?")
