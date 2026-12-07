from fastapi import FastAPI
from app.routes import upload, chat
from app.services.vector_store import list_documents, collection_count

app = FastAPI(
    title="PDF RAG Chatbot",
    description="Upload PDFs and ask questions using Retrieval-Augmented Generation.",
    version="1.0.0",
)

app.include_router(upload.router)
app.include_router(chat.router)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/api/documents")
def documents():
    return {"documents": list_documents(), "total_chunks": collection_count()}
