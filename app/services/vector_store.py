
import chromadb

from app.config import settings


# Initialize ChromaDB client
_client = chromadb.PersistentClient(
    path=settings.chroma_path
)

# Create or retrieve collection
_collection = _client.get_or_create_collection(
    name="pdf_knowledge_base",
    metadata={"hnsw:space": "cosine"}
)


def add_chunks(
    chunks: list[str],
    metadatas: list[dict],
    ids: list[str],
    embeddings: list[list[float]]
):
    _collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=embeddings
    )


def search_chunks(
    query_embedding: list[float],
    top_k: int
):
    if _collection.count() == 0:
        return []

    result = _collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, _collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    matches = []

    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    for doc, metadata, distance in zip(
        docs, metas, distances
    ):
        matches.append({
            "text": doc,
            "metadata": metadata,
            "distance": float(distance)
        })

    return matches


def list_documents():
    result = _collection.get(
        include=["metadatas"]
    )

    seen = {}

    for metadata in result.get("metadatas") or []:
        filename = metadata.get("filename", "unknown")
        seen[filename] = seen.get(filename, 0) + 1

    return [
        {"filename": name, "chunks": count}
        for name, count in sorted(seen.items())
    ]


def collection_count():
    return _collection.count()
