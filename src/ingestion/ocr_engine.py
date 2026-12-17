"""Tesseract OCR engine wrapper for scanned PDF pages."""

from io import BytesIO
from typing import Tuple
import fitz  # PyMuPDF
from PIL import Image
import pytesseract

from src.config import TESSERACT_CMD


if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def ocr_pdf_page(page: fitz.Page, dpi: int = 200) -> Tuple[str, str]:
    """Render a PyMuPDF page to an image and run Tesseract OCR.

    Returns:
        Tuple of (extracted_text, warning_or_error_message).
        Empty warning string indicates clean OCR execution.
    """
    try:
        pix = page.get_pixmap(dpi=dpi)
        img_bytes = pix.tobytes("png")
        with Image.open(BytesIO(img_bytes)) as img:
            text = pytesseract.image_to_string(img) or ""
        warning = ""
        if len("".join(text.split())) < 20:
            warning = "Low OCR text yield (< 20 non-whitespace chars)."
        return text, warning
    except Exception as exc:
        return "", f"OCR failed: {exc}"
