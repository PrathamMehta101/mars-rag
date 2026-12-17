"""Format structured source citations from retrieved NASA document chunks."""

from typing import Dict, List, Tuple

from src.retrieval import RetrievedChunk


def format_citations(chunks: List[RetrievedChunk]) -> List[Dict]:
    """Build deduplicated citation records from retrieved chunks."""
    seen: set[Tuple[str, int]] = set()
    citations: List[Dict] = []

    for chunk in chunks:
        key = (chunk.document_id, int(chunk.page_number))
        if key in seen:
            continue
        seen.add(key)

        citations.append(
            {
                "document_id": chunk.document_id,
                "document_title": chunk.document_title,
                "source_file": chunk.source_file,
                "page_number": int(chunk.page_number),
                "formatted": f"[Source: {chunk.document_id}, Page {chunk.page_number}]",
            }
        )

    return citations
