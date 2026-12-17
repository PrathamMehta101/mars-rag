"""CLI script to inspect all PDFs in RAW_PDF_DIR and print a summary."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW_PDF_DIR
from src.ingestion.pdf_inspector import inspect_directory


def main() -> None:
    results = inspect_directory(RAW_PDF_DIR)
    print(f"Found {len(results)} PDF(s) in {RAW_PDF_DIR}\n")
    total_pages = 0
    total_ocr = 0

    for res in results:
        if res.error:
            print(f"[ERROR] {res.source_file}: {res.error}")
            continue
        total_pages += res.page_count
        total_ocr += len(res.ocr_needed_pages)
        print(
            f"- {res.source_file} | pages={res.page_count} "
            f"| native={len(res.native_text_pages)} | ocr_needed={len(res.ocr_needed_pages)}"
        )

    print(f"\nTotal pages: {total_pages} | Total OCR-needed pages: {total_ocr}")


if __name__ == "__main__":
    main()
