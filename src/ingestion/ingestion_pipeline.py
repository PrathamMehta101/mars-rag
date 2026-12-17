"""End-to-end PDF ingestion pipeline and extraction reporting."""

import json
from pathlib import Path
from typing import Dict, List

from src.config import PROCESSED_DATA_DIR, RAW_PDF_DIR
from src.ingestion.pdf_extractor import ExtractedPage, extract_pdf_pages


def run_ingestion(
    raw_dir: Path = RAW_PDF_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Dict:
    """Process all PDFs in raw_dir, save extracted pages, and return an extraction report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(raw_dir.glob("*.pdf"))

    all_pages: List[Dict] = []
    all_warnings: List[str] = []
    native_count = 0
    ocr_count = 0
    failed_count = 0

    for idx, pdf_path in enumerate(pdf_files, start=1):
        doc_id = f"NASA_REPORT_{idx:03d}"
        pages, warnings = extract_pdf_pages(pdf_path, document_id=doc_id)
        all_warnings.extend(warnings)

        for p in pages:
            if p.extraction_method == "native_pdf":
                native_count += 1
            elif p.extraction_method == "ocr":
                ocr_count += 1
            else:
                failed_count += 1
            all_pages.append(p.to_dict())

    report = {
        "pdfs_processed": len(pdf_files),
        "total_pages": len(all_pages),
        "native_pdf_pages": native_count,
        "ocr_pages": ocr_count,
        "failed_pages": failed_count,
        "warnings": all_warnings,
    }

    pages_path = output_dir / "extracted_pages.json"
    report_path = output_dir / "extraction_report.json"

    pages_path.write_text(json.dumps(all_pages, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
