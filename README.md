# PDF RAG Chatbot

A beginner-friendly Retrieval-Augmented Generation project:
- FastAPI backend
- PyMuPDF PDF text extraction
- Character-based chunking with overlap
- Local Sentence Transformers embeddings
- Persistent ChromaDB vector store
- OpenAI chat completion for answer generation
- Streamlit chat UI with source/page references

## 1. Requirements
- Python 3.10 or newer
- An OpenAI API key
- Internet connection on first run to download the embedding model and call the LLM

## 2. Create and activate a virtual environment

Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies
```bash
pip install -r requirements.txt
```

## 4. Configure the API key

Copy `.env.example` to `.env`, then add your API key:
```env
OPENAI_API_KEY=your_real_api_key
```

Never commit `.env` or share your API key.

## 5. Start the backend
Run from the project root:
```bash
uvicorn app.main:app --reload
```

Open API docs at http://127.0.0.1:8000/docs

## 6. Start the UI in a second terminal
Activate the same virtual environment, then run:
```bash
streamlit run streamlit_app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501).

## 7. Test the API directly

Upload:
```bash
curl -X POST "http://127.0.0.1:8000/api/upload" -F "file=@sample.pdf"
```

Ask:
```bash
curl -X POST "http://127.0.0.1:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is this document about?\"}"
```

List indexed PDFs:
```bash
curl http://127.0.0.1:8000/api/documents
```

## How the pipeline works

**Indexing:** PDF -> page text -> chunks -> embeddings -> ChromaDB.

**Querying:** question -> query embedding -> nearest chunks -> prompt with context -> OpenAI answer.

The embedding model runs locally. The answer-generation step sends the question and retrieved text to OpenAI. Do not upload confidential documents unless your organization's data policy permits it.

## Current limitations
- Scanned/image-only PDFs need OCR; this starter project reports when no selectable text is found.
- Chunking is character-based for learning simplicity.
- Retrieval returns the top-k nearest chunks; production systems should add relevance thresholds, reranking and evaluation.
- The starter app does not yet isolate documents by user or tenant.
