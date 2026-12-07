from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.config import settings
from app.services.pdf_loader import extract_pdf_pages
from app.services.chunking import split_text
from app.services.embedding import embed_texts
from app.services.vector_store import add_chunks

router = APIRouter(prefix="/api", tags=["documents"])

@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    stored_name = f"{uuid4().hex}_{filename}"
    destination = Path(settings.upload_dir) / stored_name
    destination.write_bytes(content)

    try:
        pages = extract_pdf_pages(str(destination))
        if not pages:
            raise HTTPException(
                status_code=422,
                detail="No selectable text found. This may be a scanned PDF; OCR is not included yet.",
            )

        all_chunks, metadatas, ids = [], [], []
        for page_data in pages:
            page_chunks = split_text(
                page_data["text"], settings.chunk_size, settings.chunk_overlap
            )
            for chunk_index, chunk in enumerate(page_chunks):
                all_chunks.append(chunk)
                metadatas.append({
                    "filename": filename,
                    "stored_name": stored_name,
                    "page": page_data["page"],
                    "chunk_index": chunk_index,
                })
                ids.append(f"{stored_name}_{page_data['page']}_{chunk_index}")

        vectors = embed_texts(all_chunks)
        add_chunks(all_chunks, metadatas, ids, vectors)
        return {
            "message": "PDF indexed successfully.",
            "filename": filename,
            "pages_with_text": len(pages),
            "chunks_created": len(all_chunks),
        }
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not process PDF: {exc}") from exc
