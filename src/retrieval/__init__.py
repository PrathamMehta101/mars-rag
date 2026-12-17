"""Retrieval modules: semantic, BM25 keyword, hybrid RRF, and reranking."""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class RetrievedChunk:
    """Consistent retrieval result structure across all retrievers."""

    chunk_id: str
    text: str
    document_id: str
    document_title: str
    source_file: str
    page_number: int
    score: float
    metadata: Dict = field(default_factory=dict)
