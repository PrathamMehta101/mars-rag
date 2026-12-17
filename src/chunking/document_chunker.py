"""Chunk extracted PDF pages using LangChain's RecursiveCharacterTextSplitter."""

import json
from pathlib import Path
from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, PROCESSED_DATA_DIR


def chunk_pages(
    pages: List[Dict],
    chunk_size_tokens: int = CHUNK_SIZE,
    chunk_overlap_tokens: int = CHUNK_OVERLAP,
    min_chunk_chars: int = 40,
) -> List[Dict]:
    """Split extracted pages into overlapping chunks while preserving metadata.

    Uses ~4 characters per token as a fast, dependency-free approximation.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_tokens * 4,
        chunk_overlap=chunk_overlap_tokens * 4,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict] = []
    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            continue

        split_texts = splitter.split_text(text)
        doc_id = page.get("document_id", "UNKNOWN")
        page_num = int(page.get("page_number", 0))

        for idx, chunk_text in enumerate(split_texts, start=1):
            cleaned = chunk_text.strip()
            if len(cleaned) < min_chunk_chars and len(split_texts) > 1:
                continue

            chunk_id = f"{doc_id}_p{page_num}_c{idx}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": cleaned,
                    "document_id": doc_id,
                    "source_file": page.get("source_file", ""),
                    "document_title": page.get("document_title", ""),
                    "page_number": page_num,
                    "section": page.get("section", ""),
                    "extraction_method": page.get("extraction_method", ""),
                }
            )

    return chunks


def save_chunks(chunks: List[Dict], output_path: Path | None = None) -> Path:
    """Persist chunks to JSON so indexing does not require repeating OCR."""
    target = output_path or (PROCESSED_DATA_DIR / "chunks.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def load_chunks(input_path: Path | None = None) -> List[Dict]:
    """Load previously saved chunks from JSON."""
    target = input_path or (PROCESSED_DATA_DIR / "chunks.json")
    return json.loads(target.read_text(encoding="utf-8"))
