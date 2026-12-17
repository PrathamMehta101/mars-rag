"""Page-level PDF text extraction with automatic OCR fallback."""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple
import fitz  # PyMuPDF

from src.ingestion.ocr_engine import ocr_pdf_page
from src.ingestion.pdf_inspector import MIN_NATIVE_TEXT_CHARS
from src.ingestion.text_cleaner import clean_extracted_text


@dataclass
class ExtractedPage:
    """Structured representation of a single extracted PDF page."""

    document_id: str
    source_file: str
    document_title: str
    page_number: int
    section: str
    extraction_method: str  # "native_pdf" | "ocr" | "failed"
    text: str
    warning: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


def extract_pdf_pages(
    pdf_path: Path,
    document_id: str,
    min_native_chars: int = MIN_NATIVE_TEXT_CHARS,
) -> Tuple[List[ExtractedPage], List[str]]:
    """Extract all pages from a PDF, using OCR only when native text is insufficient."""
    pages: List[ExtractedPage] = []
    warnings: List[str] = []

    try:
        with fitz.open(pdf_path) as doc:
            metadata = doc.metadata or {}
            doc_title = (metadata.get("title") or "").strip() or pdf_path.stem

            for page_num, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                non_ws_len = len("".join(raw_text.split()))

                if non_ws_len >= min_native_chars:
                    cleaned = clean_extracted_text(raw_text)
                    pages.append(
                        ExtractedPage(
                            document_id=document_id,
                            source_file=pdf_path.name,
                            document_title=doc_title,
                            page_number=page_num,
                            section="",
                            extraction_method="native_pdf",
                            text=cleaned,
                        )
                    )
                else:
                    ocr_text, ocr_warning = ocr_pdf_page(page)
                    cleaned = clean_extracted_text(ocr_text)
                    method = "ocr" if cleaned else "failed"
                    if ocr_warning:
                        msg = f"{pdf_path.name} p.{page_num}: {ocr_warning}"
                        warnings.append(msg)
                    pages.append(
                        ExtractedPage(
                            document_id=document_id,
                            source_file=pdf_path.name,
                            document_title=doc_title,
                            page_number=page_num,
                            section="",
                            extraction_method=method,
                            text=cleaned,
                            warning=ocr_warning,
                        )
                    )
    except Exception as exc:
        warnings.append(f"{pdf_path.name}: Failed to open PDF ({exc})")

    return pages, warnings
