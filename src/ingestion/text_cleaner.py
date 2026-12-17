"""Text cleaning utilities preserving scientific content and structure."""

import re


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and remove control characters without stripping scientific content."""
    if not text:
        return ""

    # Remove null bytes and non-printable control characters except newlines/tabs
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Normalize Windows/Mac line endings
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive blank lines (3+ -> 2)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # Collapse multiple spaces/tabs on a line
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()
