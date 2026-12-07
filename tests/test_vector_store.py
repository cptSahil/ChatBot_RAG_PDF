import uuid
import chromadb
import pytest

from app.services import vector_store


@pytest.fixture
def test_store(monkeypatch):
    """Create an isolated in-memory ChromaDB collection."""

    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name=f"test_collection_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"}
    )

    # Replace the application's real collection for this test.
    monkeypatch.setattr(
        vector_store,
        "_collection",
        collection
    )

    return vector_store


def test_add_chunks(test_store):
    test_store.add_chunks(
        chunks=["Python testing", "Java automation"],
        metadatas=[
            {"filename": "python.pdf", "page": 1},
            {"filename": "java.pdf", "page": 2}
        ],
        ids=["chunk1", "chunk2"],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
    )

    assert test_store.collection_count() == 2


def test_search_chunks_returns_relevant_results(test_store):
    test_store.add_chunks(
        chunks=["Python automation testing", "Java programming"],
        metadatas=[
            {"filename": "python.pdf", "page": 1},
            {"filename": "java.pdf", "page": 2}
        ],
        ids=["chunk1", "chunk2"],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
    )

    results = test_store.search_chunks(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["text"] == "Python automation testing"


def test_search_chunks_returns_metadata(test_store):
    test_store.add_chunks(
        chunks=["Python testing"],
        metadatas=[
            {"filename": "python.pdf", "page": 3}
        ],
        ids=["chunk1"],
        embeddings=[[1.0, 0.0, 0.0]]
    )

    results = test_store.search_chunks(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1
    )

    assert results[0]["metadata"]["filename"] == "python.pdf"
    assert results[0]["metadata"]["page"] == 3
    assert isinstance(results[0]["distance"], float)


def test_search_chunks_returns_empty_list_for_empty_database(test_store):
    results = test_store.search_chunks(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5
    )

    assert results == []


def test_list_documents_returns_document_counts(test_store):
    test_store.add_chunks(
        chunks=["Python basics", "Python advanced", "Java basics"],
        metadatas=[
            {"filename": "python.pdf"},
            {"filename": "python.pdf"},
            {"filename": "java.pdf"}
        ],
        ids=["chunk1", "chunk2", "chunk3"],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0]
        ]
    )

    documents = test_store.list_documents()

    assert documents == [
        {"filename": "java.pdf", "chunks": 1},
        {"filename": "python.pdf", "chunks": 2}
    ]


def test_collection_count_returns_correct_count(test_store):
    assert test_store.collection_count() == 0

    test_store.add_chunks(
        chunks=["First chunk", "Second chunk"],
        metadatas=[
            {"filename": "sample.pdf"},
            {"filename": "sample.pdf"}
        ],
        ids=["chunk1", "chunk2"],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
    )

    assert test_store.collection_count() == 2
