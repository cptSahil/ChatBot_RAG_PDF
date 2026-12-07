import fitz

def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """Return non-empty page text with 1-based page numbers."""
    pages = []
    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_number, "text": text})
    return pages
