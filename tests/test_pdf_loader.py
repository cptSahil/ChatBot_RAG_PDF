
import fitz
import pytest

from app.services.pdf_loader import extract_pdf_pages


def create_test_pdf(file_path, page_texts):
    """Create a temporary PDF with the supplied page contents."""
    document = fitz.open()

    for text in page_texts:
        page = document.new_page()

        if text:
            page.insert_text((72, 72), text)

    document.save(file_path)
    document.close()


def test_extract_pdf_pages_returns_text(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path, ["Hello PDF"])

    pages = extract_pdf_pages(str(pdf_path))

    assert len(pages) == 1
    assert pages[0]["page"] == 1
    assert "Hello PDF" in pages[0]["text"]


def test_extract_pdf_pages_handles_multiple_pages(tmp_path):
    pdf_path = tmp_path / "multiple.pdf"
    create_test_pdf(pdf_path, ["First page", "Second page", "Third page"])

    pages = extract_pdf_pages(str(pdf_path))

    assert len(pages) == 3
    assert [page["page"] for page in pages] == [1, 2, 3]


def test_extract_pdf_pages_ignores_empty_pages(tmp_path):
    pdf_path = tmp_path / "empty_page.pdf"
    create_test_pdf(pdf_path, ["First page", "", "Third page"])

    pages = extract_pdf_pages(str(pdf_path))

    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert pages[1]["page"] == 3


def test_extract_pdf_pages_returns_empty_list_for_blank_pdf(tmp_path):
    pdf_path = tmp_path / "blank.pdf"
    create_test_pdf(pdf_path, ["", ""])

    pages = extract_pdf_pages(str(pdf_path))

    assert pages == []


def test_extract_pdf_pages_raises_error_for_invalid_pdf(tmp_path):
    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_text("This is not a valid PDF", encoding="utf-8")

    with pytest.raises(fitz.FileDataError):
        extract_pdf_pages(str(pdf_path))


def test_extract_pdf_pages_raises_error_for_missing_file(tmp_path):
    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(fitz.FileNotFoundError):
        extract_pdf_pages(str(pdf_path))
