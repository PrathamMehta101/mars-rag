"""Inspect PDFs to determine page counts and identify pages needing OCR."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import fitz  # PyMuPDF


MIN_NATIVE_TEXT_CHARS = 50


@dataclass
class PDFInspectionResult:
    """Inspection summary for a single PDF file."""

    source_file: str
    file_path: Path
    document_title: str
    page_count: int
    native_text_pages: List[int] = field(default_factory=list)
    ocr_needed_pages: List[int] = field(default_factory=list)
    error: str = ""


def inspect_pdf(pdf_path: Path, min_chars: int = MIN_NATIVE_TEXT_CHARS) -> PDFInspectionResult:
    """Inspect a PDF file and classify pages as native-text or OCR-needed."""
    try:
        with fitz.open(pdf_path) as doc:
            metadata = doc.metadata or {}
            title = (metadata.get("title") or "").strip() or pdf_path.stem
            native_pages: List[int] = []
            ocr_pages: List[int] = []

            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                non_ws_len = len("".join(text.split()))
                if non_ws_len >= min_chars:
                    native_pages.append(idx)
                else:
                    ocr_pages.append(idx)

            return PDFInspectionResult(
                source_file=pdf_path.name,
                file_path=pdf_path,
                document_title=title,
                page_count=len(doc),
                native_text_pages=native_pages,
                ocr_needed_pages=ocr_pages,
            )
    except Exception as exc:
        return PDFInspectionResult(
            source_file=pdf_path.name,
            file_path=pdf_path,
            document_title=pdf_path.stem,
            page_count=0,
            error=str(exc),
        )


def inspect_directory(pdf_dir: Path, min_chars: int = MIN_NATIVE_TEXT_CHARS) -> List[PDFInspectionResult]:
    """Inspect all PDF files in a directory sorted by filename."""
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    return [inspect_pdf(p, min_chars=min_chars) for p in pdf_files]
