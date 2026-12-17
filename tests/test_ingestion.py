"""Unit tests for Phase 2: PDF inspection, extraction, OCR fallback, and metadata."""

from pathlib import Path
from unittest.mock import patch
import fitz  # PyMuPDF

from src.ingestion.pdf_inspector import inspect_pdf
from src.ingestion.pdf_extractor import extract_pdf_pages
from src.ingestion.text_cleaner import clean_extracted_text


def _create_sample_pdf(path: Path, pages_text: list[str]) -> None:
    """Helper to create a multi-page PDF with given text per page."""
    doc = fitz.open()
    doc.set_metadata({"title": "Sample Mars Report"})
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def test_clean_extracted_text_preserves_content():
    raw = "Radiation   dose:\x00  1.8 mSv/day\r\n\r\n\r\nNext   line."
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Radiation dose: 1.8 mSv/day\n\nNext line."


def test_inspect_pdf_classifies_native_and_ocr_pages(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    long_text = "Mars exploration requires careful radiation shielding and life support systems."
    _create_sample_pdf(pdf_path, [long_text, ""])

    result = inspect_pdf(pdf_path)
    assert result.page_count == 2
    assert result.document_title == "Sample Mars Report"
    assert result.native_text_pages == [1]
    assert result.ocr_needed_pages == [2]


def test_extract_pdf_pages_with_ocr_fallback_and_metadata(tmp_path: Path):
    pdf_path = tmp_path / "mixed.pdf"
    long_text = "Mars exploration requires careful radiation shielding and life support systems."
    _create_sample_pdf(pdf_path, [long_text, ""])

    with patch("src.ingestion.pdf_extractor.ocr_pdf_page", return_value=("Scanned OCR text on page 2.", "")):
        pages, warnings = extract_pdf_pages(pdf_path, document_id="NASA_REPORT_001")

    assert len(pages) == 2
    assert warnings == []

    p1, p2 = pages
    assert p1.document_id == "NASA_REPORT_001"
    assert p1.source_file == "mixed.pdf"
    assert p1.document_title == "Sample Mars Report"
    assert p1.page_number == 1
    assert p1.extraction_method == "native_pdf"
    assert "radiation shielding" in p1.text

    assert p2.page_number == 2
    assert p2.extraction_method == "ocr"
    assert p2.text == "Scanned OCR text on page 2."
